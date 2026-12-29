import os
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import (
    balanced_accuracy_score,
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    cohen_kappa_score,
    brier_score_loss,
    log_loss,
)
from sklearn.calibration import calibration_curve

from datasets import tuab_dataset
from models import model_for_tuab


# ---------------------------------------------------------
# Reference scores from CBraMod ICLR 2025 Paper (Table 14)
# ---------------------------------------------------------
PAPER_BENCHMARKS = {
    "BIOT": {"bal_acc": 0.7959, "pr_auc": 0.8792, "roc_auc": 0.8815},
    "LaBraM-Base": {"bal_acc": 0.8140, "pr_auc": 0.8965, "roc_auc": 0.9022},
    "CBraMod\n(excl. TUAB)": {"bal_acc": 0.8249, "pr_auc": 0.9221, "roc_auc": 0.9156},
    "CBraMod\n(Full)": {"bal_acc": 0.8289, "pr_auc": 0.9258, "roc_auc": 0.9227},
}

# Logged training dynamics from your terminal output (Epochs 1-5)
LOGGED_HISTORY = {
    "epochs": [1, 2, 3, 4, 5],
    "val_roc_auc": [0.89865, 0.91561, 0.90410, 0.88747, 0.88752],
    "val_pr_auc": [0.91529, 0.92882, 0.91534, 0.90015, 0.89951],
    "val_bal_acc": [0.81591, 0.83945, 0.82502, 0.81155, 0.81297],
    "train_loss": [0.42886, 0.35714, 0.31915, 0.28406, 0.26177],
}


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark CBraMod TUAB checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/mnt/e/NITA/Repo-Execution/CBraMod/saved_weights/tuab_fast/epoch2_acc_0.81580_pr_0.89619_roc_0.89005.pth",
    )
    parser.add_argument(
        "--datasets_dir",
        type=str,
        default=os.path.expanduser("~/datasets/memmap_tuab"),
    )
    parser.add_argument("--classifier", type=str, default="avgpooling_patch_reps")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="benchmark_results")
    return parser.parse_args()


def load_model(args, device):
    # Minimal namespace compatible with model_for_tuab.Model
    model_params = argparse.Namespace(
        use_pretrained_weights=False,
        foundation_dir="",
        classifier=args.classifier,
        dropout=args.dropout,
        cuda=args.cuda,
        num_of_classes=1,
    )
    model = model_for_tuab.Model(model_params).to(device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


@torch.no_grad()
def predict(model, loader, device):
    all_probs, all_labels = [], []
    for x, y in tqdm(loader, desc="Running test inference"):
        x = x.to(device, non_blocking=True)
        logits = model(x).squeeze(-1)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.numpy().astype(int).ravel())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "n_samples": int(len(y_true)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "raw_accuracy": float(accuracy_score(y_true, y_pred)),
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auc_pr": float(average_precision_score(y_true, y_prob)),
        "sensitivity_abnormal_recall": float(sens),
        "specificity_normal_recall": float(spec),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7))),
        "confusion_matrix": cm.tolist(),
    }


def plot_paper_comparison(metrics, out_dir):
    models = list(PAPER_BENCHMARKS.keys()) + ["Your Run\n(tuab_fast)"]
    bal_accs = [PAPER_BENCHMARKS[m]["bal_acc"] for m in PAPER_BENCHMARKS] + [metrics["balanced_accuracy"]]
    pr_aucs = [PAPER_BENCHMARKS[m]["pr_auc"] for m in PAPER_BENCHMARKS] + [metrics["auc_pr"]]
    roc_aucs = [PAPER_BENCHMARKS[m]["roc_auc"] for m in PAPER_BENCHMARKS] + [metrics["auroc"]]

    x = np.arange(len(models))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5.5))
    b1 = ax.bar(x - w, bal_accs, w, label="Balanced Accuracy")
    b2 = ax.bar(x, pr_aucs, w, label="AUC-PR")
    b3 = ax.bar(x + w, roc_aucs, w, label="AUROC")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.4f}", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, rotation=0)

    ax.set_ylim(0.75, 0.96)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.5)
    ax.set_ylabel("Score")
    ax.set_title("TUAB Test Benchmark: Your Run vs. CBraMod Paper (Table 14)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "1_paper_comparison.png"), dpi=200)
    plt.close()


def plot_confusion_matrices(cm, out_dir):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    for ax, data, title, fmt in [
        (axes[0], cm, "Confusion Matrix (Counts)", "d"),
        (axes[1], cm_norm, "Confusion Matrix (Row-Normalized)", ".3f"),
    ]:
        im = ax.imshow(data, cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal (0)", "Abnormal (1)"])
        ax.set_yticklabels(["Normal (0)", "Abnormal (1)"])
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(title)
        thresh = data.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = format(data[i, j], fmt)
                ax.text(j, i, val, ha="center", va="center",
                        color="white" if data[i, j] > thresh else "black", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "2_confusion_matrix.png"), dpi=200)
    plt.close()


def plot_roc_pr(y_true, y_prob, metrics, opt_thresh, out_dir):
    fpr, tpr, roc_thr = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    opt_idx = np.argmin(np.abs(roc_thr - opt_thresh))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].plot(fpr, tpr, lw=2, label=f"AUROC = {metrics['auroc']:.5f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[0].scatter(fpr[opt_idx], tpr[opt_idx], color="red", zorder=5,
                    label=f"Best Youden J (thr={opt_thresh:.3f})")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].set_title("ROC Curve (TUAB Test)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(rec, prec, lw=2, color="darkorange", label=f"AUC-PR = {metrics['auc_pr']:.5f}")
    baseline = y_true.mean()
    axes[1].axhline(baseline, linestyle="--", color="gray", lw=1, label=f"Positive rate = {baseline:.3f}")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve (TUAB Test)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "3_roc_pr_curves.png"), dpi=200)
    plt.close()


def plot_threshold_and_calibration(y_true, y_prob, out_dir):
    thrs = np.linspace(0.05, 0.95, 91)
    bal_accs, f1s, sens_list, spec_list = [], [], [], []
    for t in thrs:
        pred = (y_prob >= t).astype(int)
        cm = confusion_matrix(y_true, pred)
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        sens_list.append(sens)
        spec_list.append(spec)
        bal_accs.append(0.5 * (sens + spec))
        f1s.append(f1_score(y_true, pred, zero_division=0))

    best_idx = int(np.argmax(bal_accs))
    best_thr = float(thrs[best_idx])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    axes[0].plot(thrs, bal_accs, label=f"Balanced Acc (peak={bal_accs[best_idx]:.4f} @ {best_thr:.2f})", lw=2)
    axes[0].plot(thrs, f1s, label="F1 Score", lw=1.8)
    axes[0].plot(thrs, sens_list, "--", label="Sensitivity (Abnormal)")
    axes[0].plot(thrs, spec_list, "--", label="Specificity (Normal)")
    axes[0].axvline(0.5, color="gray", linestyle=":", label="Default thr=0.50")
    axes[0].axvline(best_thr, color="red", linestyle=":", label=f"Optimal thr={best_thr:.2f}")
    axes[0].set_xlabel("Decision Threshold")
    axes[0].set_ylabel("Metric Value")
    axes[0].set_title("Threshold Sweep (TUAB Test)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=12, strategy="uniform")
    axes[1].plot(prob_pred, prob_true, "s-", label="Model Calibration")
    axes[1].plot([0, 1], [0, 1], "--", color="gray", label="Perfectly Calibrated")
    axes[1].set_xlabel("Mean Predicted Probability (Abnormal)")
    axes[1].set_ylabel("Observed Fraction of Abnormals")
    axes[1].set_title("Reliability / Calibration Curve")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "4_threshold_calibration.png"), dpi=200)
    plt.close()
    return best_thr


def plot_training_dynamics(out_dir):
    ep = LOGGED_HISTORY["epochs"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].plot(ep, LOGGED_HISTORY["val_roc_auc"], "o-", label="Val AUROC", lw=2)
    axes[0].plot(ep, LOGGED_HISTORY["val_pr_auc"], "s-", label="Val AUC-PR", lw=2)
    axes[0].plot(ep, LOGGED_HISTORY["val_bal_acc"], "^-", label="Val Balanced Acc", lw=2)
    axes[0].axvline(2, color="green", linestyle="--", alpha=0.7, label="Best Epoch (2)")
    axes[0].set_xticks(ep)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Score")
    axes[0].set_title("Validation Metrics Across Epochs")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(ep, LOGGED_HISTORY["train_loss"], "o-", color="crimson", lw=2, label="Train Mean Loss")
    axes[1].axvline(2, color="green", linestyle="--", alpha=0.7, label="Best Val Checkpoint")
    axes[1].set_xticks(ep)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("BCE Loss")
    axes[1].set_title("Training Loss vs. Overfitting Onset")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "5_training_dynamics.png"), dpi=200)
    plt.close()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")

    # Build test DataLoader using your repo's LoadDataset
    ds_params = argparse.Namespace(
        datasets_dir=args.datasets_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    loaders = tuab_dataset.LoadDataset(ds_params).get_data_loader()
    test_loader = loaders["test"]

    model = load_model(args, device)
    y_true, y_prob = predict(model, test_loader, device)

    # Save raw predictions for later ensembling / error analysis
    np.savez_compressed(
        os.path.join(args.out_dir, "tuab_test_predictions.npz"),
        y_true=y_true,
        y_prob=y_prob,
    )

    metrics_default = compute_metrics(y_true, y_prob, threshold=0.5)
    best_thr = plot_threshold_and_calibration(y_true, y_prob, args.out_dir)
    metrics_optimal = compute_metrics(y_true, y_prob, threshold=best_thr)

    fpr, tpr, roc_thr = roc_curve(y_true, y_prob)
    youden_thr = float(roc_thr[np.argmax(tpr - fpr)])

    plot_paper_comparison(metrics_default, args.out_dir)
    plot_confusion_matrices(np.array(metrics_default["confusion_matrix"]), args.out_dir)
    plot_roc_pr(y_true, y_prob, metrics_default, youden_thr, args.out_dir)
    plot_training_dynamics(args.out_dir)

    report = {
        "checkpoint": args.checkpoint,
        "classifier": args.classifier,
        "test_metrics_at_0.5": metrics_default,
        "test_metrics_at_optimal_bal_acc_thr": metrics_optimal,
        "youden_j_threshold": youden_thr,
        "paper_benchmarks_table14": PAPER_BENCHMARKS,
    }
    report_path = os.path.join(args.out_dir, "benchmark_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== TUAB Test Benchmark (thr=0.50) ===")
    for k, v in metrics_default.items():
        if k != "confusion_matrix":
            print(f"  {k:30s}: {v:.5f}" if isinstance(v, float) else f"  {k:30s}: {v}")
    print(f"\n=== Optimal Balanced Acc Threshold ({best_thr:.3f}) ===")
    print(f"  Balanced Acc : {metrics_optimal['balanced_accuracy']:.5f} "
          f"(Sens={metrics_optimal['sensitivity_abnormal_recall']:.5f}, "
          f"Spec={metrics_optimal['specificity_normal_recall']:.5f})")
    print(f"\nSaved report and 5 graphs to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
