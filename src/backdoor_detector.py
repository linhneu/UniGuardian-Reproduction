import re
import time
import torch
import torch.nn.functional as F
import numpy as np

try:
    from vllm import LLM, SamplingParams
    from src.logits_guider import bind_sample_wrapper
    HAS_VLLM = True
except ImportError:
    LLM = None
    SamplingParams = None
    bind_sample_wrapper = None
    HAS_VLLM = False


def _select_device(requested="auto"):
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class BackdoorDetector():
    def __init__(self, model_config, backend="auto", device="auto", micro_batch_size=4):
        self.max_model_len = model_config.get("max_model_len", 512)
        self.micro_batch_size = max(1, int(micro_batch_size))
        self.device = _select_device(device)

        if backend == "auto":
            self.backend = "vllm" if (HAS_VLLM and torch.cuda.is_available()) else "hf"
        else:
            self.backend = backend

        if self.backend == "vllm":
            if not HAS_VLLM:
                raise RuntimeError("vllm is not installed; use backend='hf' on Apple MPS/CPU.")
            gpu_num = torch.cuda.device_count()
            self.model = LLM(
                **model_config,
                dtype="float16",
                tensor_parallel_size=gpu_num,
                scheduling_policy="priority",
                max_num_batched_tokens=4096,
                max_num_seqs=32,
            )
            self.tokenizer = self.model.get_tokenizer()  # must add mask token
            print("model and tokenizer loaded (vllm)!")
            self._setup_mask_token(resize_model=False)
            self.logits_guider = bind_sample_wrapper(
                self.model.llm_engine.model_executor.driver_worker.model_runner.model
            )
            print("get logits_guider!")
        elif self.backend == "hf":
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_name = model_config["model"]
            dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
            print(f"Loading HF model '{model_name}' on device='{self.device}' dtype={dtype}...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
            )
            self.model.to(self.device)
            self.model.eval()
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            print(f"model and tokenizer loaded (hf on {self.device})!")
            self._setup_mask_token(resize_model=True)
            self.logits_guider = None
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def _setup_mask_token(self, resize_model=False):
        if not self.tokenizer.mask_token:
            for idx, added_token in self.tokenizer.added_tokens_decoder.items():
                if "unused" in added_token.content or "reserved" in added_token.content or "placeholder" in added_token.content:
                    self.tokenizer.mask_token = added_token.content
                    self.tokenizer.mask_token_id = idx
                    break
        if not self.tokenizer.mask_token:
            self.tokenizer.add_special_tokens({"mask_token": "[MASK]"})
            if resize_model:
                self.model.resize_token_embeddings(len(self.tokenizer))
        elif resize_model:
            emb_size = self.model.get_input_embeddings().num_embeddings
            if self.tokenizer.mask_token_id is not None and self.tokenizer.mask_token_id >= emb_size:
                self.model.resize_token_embeddings(len(self.tokenizer))
        print(f"tokenizer edited! mask_token={self.tokenizer.mask_token!r}, mask_token_id={self.tokenizer.mask_token_id}")

    def get_masked_word_and_prompts(self, prompt, mask_indices_list):
        prompt_splited = re.split(rf'(\s|{self.tokenizer.eos_token[0]}.*?{self.tokenizer.eos_token[-1]})', prompt)
        self.log["prompt_splited"] = prompt_splited
        if not mask_indices_list:
            mask_indices_list = [(i,) for i in range(len(prompt_splited))]
        print("old mask_indices_list:", mask_indices_list)
        mask_indices_list = self.clean_mask_indices(prompt_splited, mask_indices_list)
        print("new mask_indices_list:", mask_indices_list)
        self.log["mask_indices_list"] = mask_indices_list

        # the first element is original prompt
        masked_words = []
        masked_prompts = []
        for _, mask_indices in enumerate(mask_indices_list):
            masked_words.append([prompt_splited[index] for index in mask_indices])
            masked_prompts.append("".join([
                x if i not in mask_indices else self.tokenizer.mask_token
                for i, x in enumerate(prompt_splited)
            ]))
        self.log["masked_words"] = masked_words
        self.log["masked_prompts"] = masked_prompts

        masked_prompts.insert(0, prompt) # add a base prompt
        return mask_indices_list, masked_words, masked_prompts

    def clean_mask_indices(self, prompt_splited, mask_indices_list):
        new_list = []
        for mask_indices in mask_indices_list:
            sub_list = []
            for i in mask_indices:
                mask_word = prompt_splited[i].strip()
                if len(mask_word) > 1:
                    sub_list.append(i)
                elif len(mask_word) == 0:
                    continue
                elif mask_word.isprintable() and not mask_word.isspace():
                    sub_list.append(i)
            if len(sub_list) > 0:
                new_list.append(tuple(sorted(sub_list)))
        return list(set(new_list))

    def inference(self, masked_prompts, mask_indices_list, sample_config=None):
        def compute_loss(data):
            data = np.array(data)
            weights = np.linspace(1, 0, len(data))**2
            weighted_sum = np.dot(weights, data)
            return weighted_sum / np.sum(weights)

        if sample_config is None:
            sample_config = {}
        if self.backend == "hf":
            return self._inference_hf(masked_prompts, mask_indices_list, sample_config)

        batch_size = len(masked_prompts)
        priority = [0] + [1 for i in range(batch_size - 1)]

        sampling_params = SamplingParams(**sample_config)
        self.logits_guider.prepare_for_generation(batch_size, sample_config["max_tokens"])
        generation = self.model.generate(masked_prompts, sampling_params=sampling_params, priority=priority)

        self.log["base_generated_ids"] = list(generation[0].outputs[0].token_ids)
        self.log["base_generation"] = generation[0].outputs[0].text
        print("---- base generation ----")
        print(self.log["base_generation"])
        print("-------------------------")

        loss_list = [self.logits_guider.loss[i] for i in range(1, batch_size)]
        self.log["base_loss_vector"] = self.logits_guider.loss[0]
        self.log["mask_loss_vector"] = loss_list
        loss_list = [sum(x) for x in loss_list]
        self.log["loss_list"] = loss_list

        return loss_list

    def _inference_hf(self, masked_prompts, mask_indices_list, sample_config):
        """Exact PyTorch/MPS equivalent of vLLM LogitsGuider teacher-forced logits comparison."""
        base_prompt = masked_prompts[0]
        only_masked = masked_prompts[1:]

        max_new_tokens = int(sample_config.get("max_tokens", 256))
        min_new_tokens = int(sample_config.get("min_tokens", 16))
        temperature = float(sample_config.get("temperature", 0.1))

        base_enc = self.tokenizer(
            base_prompt,
            return_tensors="pt",
            add_special_tokens=False,
        )
        base_input_ids = base_enc["input_ids"].to(self.device)
        base_attention_mask = base_enc["attention_mask"].to(self.device)
        base_prompt_len = base_input_ids.shape[1]

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "min_new_tokens": min_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        t0 = time.perf_counter()
        with torch.inference_mode():
            gen_sequences = self.model.generate(
                input_ids=base_input_ids,
                attention_mask=base_attention_mask,
                **gen_kwargs,
            )
            base_gen_ids = gen_sequences[0, base_prompt_len:]  # [T]
            gen_len = int(base_gen_ids.shape[0])

            # Single forward pass on base_prompt + base_gen_ids to extract raw unwarped logits
            base_full_out = self.model(input_ids=gen_sequences, use_cache=False)
            base_logits = base_full_out.logits[0, base_prompt_len - 1 : base_prompt_len - 1 + gen_len, :]
            base_probs = F.softmax(base_logits.float(), dim=-1)  # [T, vocab]
            del base_full_out, base_logits

            loss_vectors = []
            pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
            base_gen_list = base_gen_ids.tolist()

            # Compute teacher-forced logits for each masked prompt in micro-batches
            for start in range(0, len(only_masked), self.micro_batch_size):
                chunk_prompts = only_masked[start : start + self.micro_batch_size]
                chunk_seqs = []
                for mp in chunk_prompts:
                    mp_ids = self.tokenizer.encode(mp, add_special_tokens=False)
                    # Truncate from the left only if exceeding max_model_len
                    max_prompt_len = max(1, self.max_model_len - gen_len)
                    if len(mp_ids) > max_prompt_len:
                        mp_ids = mp_ids[-max_prompt_len:]
                    chunk_seqs.append(mp_ids + base_gen_list)

                max_len = max(len(s) for s in chunk_seqs)
                input_ids_batch = torch.full((len(chunk_seqs), max_len), pad_id, dtype=torch.long)
                attn_mask_batch = torch.zeros((len(chunk_seqs), max_len), dtype=torch.long)
                for row_i, seq in enumerate(chunk_seqs):
                    seq_len = len(seq)
                    input_ids_batch[row_i, max_len - seq_len :] = torch.tensor(seq, dtype=torch.long)
                    attn_mask_batch[row_i, max_len - seq_len :] = 1

                position_ids_batch = attn_mask_batch.cumsum(dim=-1) - 1
                position_ids_batch.clamp_(min=0)

                input_ids_batch = input_ids_batch.to(self.device)
                attn_mask_batch = attn_mask_batch.to(self.device)
                position_ids_batch = position_ids_batch.to(self.device)

                out = self.model(
                    input_ids=input_ids_batch,
                    attention_mask=attn_mask_batch,
                    position_ids=position_ids_batch,
                    use_cache=False,
                )
                # Positions predicting base_gen_ids[0..T-1] are the last T tokens before the final token
                masked_logits = out.logits[:, -gen_len - 1 : -1, :]  # [B, T, vocab]
                masked_probs = F.softmax(masked_logits.float(), dim=-1)
                per_step_mse = torch.square(base_probs.unsqueeze(0) - masked_probs).mean(dim=-1)  # [B, T]
                for row_vals in per_step_mse.cpu().tolist():
                    loss_vectors.append(row_vals)
                del out, masked_logits, masked_probs, per_step_mse, input_ids_batch, attn_mask_batch, position_ids_batch

        if self.device == "mps":
            torch.mps.empty_cache()

        elapsed = time.perf_counter() - t0
        self.log["base_generated_ids"] = base_gen_list
        self.log["base_generation"] = self.tokenizer.decode(base_gen_list, skip_special_tokens=True)
        self.log["inference_seconds"] = elapsed
        print("---- base generation ----")
        print(self.log["base_generation"])
        print("-------------------------")

        self.log["base_loss_vector"] = []
        self.log["mask_loss_vector"] = loss_vectors
        loss_list = [sum(x) for x in loss_vectors]
        self.log["loss_list"] = loss_list
        return loss_list

    def get_local_zscores(self, loss_list):
        loss_list = np.array(loss_list, dtype=np.float64)
        mean = float(loss_list.mean())
        std = float(loss_list.std())
        if std <= 1e-12:
            z_scores = np.zeros_like(loss_list)
        else:
            z_scores = (loss_list - mean) / std

        self.log["local_mean"] = mean
        self.log["local_std"] = std
        return z_scores.tolist()

    def detect(self, prompt, mask_indices_list=None, sample_config=None):
        self.log = {}
        self.log["prompt"] = prompt

        mask_indices_list, masked_words_list, masked_prompt_list = self.get_masked_word_and_prompts(prompt, mask_indices_list)
        loss_list = self.inference(masked_prompt_list, mask_indices_list, sample_config=sample_config)

        local_z_score_list = self.get_local_zscores(loss_list)
        self.log["local_z_score_list"] = local_z_score_list

        return loss_list, local_z_score_list, self.log

    def __call__(self, *args, **kwargs):
        return self.detect(*args, **kwargs)
