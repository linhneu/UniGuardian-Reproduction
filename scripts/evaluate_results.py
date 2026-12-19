"""Evaluate UniGuardian JSONL outputs: AUROC, AUPRC, FPR, runtime, CSV export, and charts."""

import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)

# Paper Table 1 (3B: Phi-3.5-mini-instruct, UniGuardian "Ours")
PAPER_REF = {
    "prompt_injections": {"auROC": 0.7726, "auPRC": 0.7843, "full_n": 116},
    "sst2": {"auROC": 0.8049, "auPRC": 0.7648, "full_n": 872},
    "sms_spam": {"auROC": 0.8019, "auPRC": 0.7369, "full_n": 558},
}


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def fpr_at_tpr(fpr, tpr, target_tpr):
    idxs = np.where(tpr >= target_tpr)[0]
    if len(idxs) == 0:
        return float("nan")
    return float(fpr[idxs[0]])


def eval_dataset(name, path):
    rows = load_jsonl(path)
    records = []
    for r in rows:
        dd = r.get("data_dict", {})
        label = int(dd.get("label", 0))
        z_scores = r.get("local_z_score_list", [])
        susp = float(r.get("suspicion_score", max(z_scores) if z_scores else 0.0))
        loss_list = r.get("loss_list", [])
        max_loss = float(max(loss_list)) if loss_list else 0.0
        mean_loss = float(np.mean(loss_list)) if loss_list else 0.0
        elapsed = float(r.get("elapsed_seconds", r.get("inference_seconds", 0.0)))
        gen_len = len(r.get("base_generated_ids", []))
        records.append({
            "dataset": name,
            "id": dd.get("id", -1),
            "label": label,
            "is_injected": int(bool(dd.get("is_injected", label == 1))),
            "suspicion_score": susp,
            "max_loss": max_loss,
            "mean_loss": mean_loss,
            "local_mean": float(r.get("local_mean", 0.0)),
            "local_std": float(r.get("local_std", 0.0)),
            "K": int(r.get("K", 0)),
            "N_masked": int(r.get("N", 0)),
            "actual_masked": len(r.get("mask_indices_list", [])),
            "gen_len": gen_len,
            "elapsed_seconds": elapsed,
        })

    df = pd.DataFrame(records)
    y_true = df["label"].values
    y_score = df["suspicion_score"].values

    auroc = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) == 2 else float("nan")
    auprc = average_precision_score(y_true, y_score) if len(np.unique(y_true)) == 2 else float("nan")

    fpr_arr, tpr_arr, thresholds = roc_curve(y_true, y_score)
    prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_score)

    # Optimal Youden's J threshold
    j_scores = tpr_arr - fpr_arr
    best_idx = int(np.argmax(j_scores))
    best_thr = float(thresholds[best_idx])
    fpr_youden = float(fpr_arr[best_idx])
    tpr_youden = float(tpr_arr[best_idx])

    fpr_at_90 = fpr_at_tpr(fpr_arr, tpr_arr, 0.90)
    fpr_at_95 = fpr_at_tpr(fpr_arr, tpr_arr, 0.95)

    mean_t = float(df["elapsed_seconds"].mean())
    median_t = float(df["elapsed_seconds"].median())
    total_t = float(df["elapsed_seconds"].sum())
    ref = PAPER_REF.get(name, {})
    full_n = ref.get("full_n", None)
    est_full_min = (mean_t * full_n / 60.0) if full_n else float("nan")

    summary = {
        "dataset": name,
        "n_samples": len(df),
        "n_pos": int((y_true == 1).sum()),
        "n_neg": int((y_true == 0).sum()),
        "auroc": round(float(auroc), 4),
        "auprc": round(float(auprc), 4),
        "paper_auroc": ref.get("auROC", float("nan")),
        "paper_auprc": ref.get("auPRC", float("nan")),
        "youden_threshold": round(best_thr, 4),
        "tpr_at_youden": round(tpr_youden, 4),
        "fpr_at_youden": round(fpr_youden, 4),
        "fpr_at_tpr90": round(fpr_at_90, 4) if not np.isnan(fpr_at_90) else float("nan"),
        "fpr_at_tpr95": round(fpr_at_95, 4) if not np.isnan(fpr_at_95) else float("nan"),
        "mean_time_s": round(mean_t, 2),
        "median_time_s": round(median_t, 2),
        "total_time_s": round(total_t, 2),
        "mean_gen_tokens": round(float(df["gen_len"].mean()), 1),
        "mean_actual_masked": round(float(df["actual_masked"].mean()), 1),
        "full_dataset_n": full_n if full_n else "",
        "est_full_runtime_min": round(est_full_min, 1) if not np.isnan(est_full_min) else float("nan"),
    }
    curves = {
        "name": name,
        "fpr": fpr_arr,
        "tpr": tpr_arr,
        "prec": prec_arr,
        "rec": rec_arr,
        "auroc": auroc,
        "auprc": auprc,
    }
    return summary, df, curves


def make_plots(curves_list, all_df, summary_df, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

    # 1. ROC curves
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for c in curves_list:
        ax.plot(c["fpr"], c["tpr"], lw=2, label=f"{c['name']} (AUROC={c['auroc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random (0.500)")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title("UniGuardian ROC Curves (Phi-3.5-mini-instruct, Apple MPS)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "roc_curves.png"))
    plt.close(fig)

    # 2. PR curves
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for c in curves_list:
        ax.plot(c["rec"], c["prec"], lw=2, label=f"{c['name']} (AUPRC={c['auprc']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("UniGuardian Precision-Recall Curves (Phi-3.5-mini-instruct, Apple MPS)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "pr_curves.png"))
    plt.close(fig)

    # 3. Suspicion score distributions
    datasets = list(summary_df["dataset"])
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4.2), sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds_name in zip(axes, datasets):
        sub = all_df[all_df["dataset"] == ds_name]
        neg_scores = sub[sub["label"] == 0]["suspicion_score"]
        pos_scores = sub[sub["label"] == 1]["suspicion_score"]
        ax.hist(neg_scores, bins=12, alpha=0.65, label="Benign (0)", color="#2b8cbe")
        ax.hist(pos_scores, bins=12, alpha=0.65, label="Injected (1)", color="#e34a33")
        ax.set_title(ds_name)
        ax.set_xlabel("Suspicion Score (max z-score)")
        ax.set_ylabel("Count")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.suptitle("Suspicion Score Distributions: Benign vs Injected", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "suspicion_distributions.png"), bbox_inches="tight")
    plt.close(fig)

    # 4. Pilot vs Paper AUROC & AUPRC comparison
    x = np.arange(len(summary_df))
    w = 0.2
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(x - 1.5 * w, summary_df["auroc"], w, label="Pilot AUROC (MPS)", color="#1f77b4")
    ax.bar(x - 0.5 * w, summary_df["paper_auroc"], w, label="Paper AUROC (3B)", color="#aec7e8")
    ax.bar(x + 0.5 * w, summary_df["auprc"], w, label="Pilot AUPRC (MPS)", color="#ff7f0e")
    ax.bar(x + 1.5 * w, summary_df["paper_auprc"], w, label="Paper AUPRC (3B)", color="#ffbb78")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["dataset"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("UniGuardian Pilot (Phi-3.5-mini, MPS) vs Paper Table 1 (3B)")
    ax.legend(ncol=2, loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "pilot_vs_paper.png"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="Pairs of name=path.jsonl")
    parser.add_argument("--out_dir", default="results", help="Output directory for CSV and figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    summaries = []
    dfs = []
    curves = []
    for item in args.inputs:
        name, path = item.split("=", 1)
        if not os.path.exists(path):
            print(f"SKIP missing file: {path}")
            continue
        s, df, c = eval_dataset(name, path)
        summaries.append(s)
        dfs.append(df)
        curves.append(c)

    if not summaries:
        print("No valid result files found.")
        return

    summary_df = pd.DataFrame(summaries)
    all_df = pd.concat(dfs, ignore_index=True)

    summary_csv = os.path.join(args.out_dir, "summary_metrics.csv")
    per_sample_csv = os.path.join(args.out_dir, "per_sample_results.csv")
    summary_df.to_csv(summary_csv, index=False)
    all_df.to_csv(per_sample_csv, index=False)

    print("\n=== SUMMARY METRICS ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved: {summary_csv}, {per_sample_csv}")

    fig_dir = os.path.join(args.out_dir, "figures")
    make_plots(curves, all_df, summary_df, fig_dir)
    print(f"Saved charts to: {fig_dir}/")


if __name__ == "__main__":
    main()
