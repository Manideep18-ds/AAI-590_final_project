"""
plot_results.py
---------------
Builds the Results figures from saved outputs (no model needed, runs in seconds).

STATUS: not used for the report. The figures in the report come from
src/make_report_figures.py. This script reads older output files and the
JSON keys "eval_accuracy" / "eval_macro_f1" that the current training scripts
do not write, so plot_model_comparison() will raise KeyError on the current
outputs. Kept for reference until it is updated or removed.

Inputs (produced by earlier steps):
    reports/transformer_training_log.csv   (training + eval log from the DistilBERT run)
    reports/baseline_metrics.json          (TF-IDF + Logistic Regression report)
    reports/transformer_metrics.json       (DistilBERT test-set metrics)

Outputs:
    reports/figures/training_curves.png    (train loss vs. eval loss and macro F1 per epoch)
    reports/figures/model_comparison.png   (baseline vs. DistilBERT, accuracy and macro F1)

Usage:
    python src/plot_results.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPORTS = Path("reports")
FIG_DIR = REPORTS / "figures"


def plot_training_curves(log: pd.DataFrame):
    # The trainer log has one row per logged step. Training-loss rows have a
    # train_loss value; evaluation rows (end of each epoch) have eval_loss.
    train = log[log["train_loss"].notna()]
    evals = log[log["eval_loss"].notna()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(train["epoch"], train["train_loss"], alpha=0.5, label="Training loss (logged every 50 steps)")
    ax1.plot(evals["epoch"], evals["eval_loss"], "o-", color="tab:red", label="Validation loss (end of epoch)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss over training")
    ax1.legend()

    ax2.plot(evals["epoch"], evals["eval_macro_f1"], "o-", label="Macro F1")
    ax2.plot(evals["epoch"], evals["eval_accuracy"], "s--", label="Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_title("Validation metrics by epoch")
    ax2.set_xticks(evals["epoch"].astype(int).tolist())
    ax2.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_curves.png", dpi=150)
    plt.close(fig)


def plot_model_comparison():
    # Load the saved test-set metrics for the two models.
    with open(REPORTS / "baseline_metrics.json") as f:
        baseline = json.load(f)
    with open(REPORTS / "transformer_metrics.json") as f:
        transformer = json.load(f)

    # Bars: accuracy and macro F1 for each model on the test set.
    labels = ["Accuracy", "Macro F1"]
    baseline_scores = [
        baseline["report"]["accuracy"] if "accuracy" in baseline["report"] else None,
        baseline["macro_f1"],
    ]
    transformer_scores = [transformer["eval_accuracy"], transformer["eval_macro_f1"]]

    x = range(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([i - width / 2 for i in x], baseline_scores, width, label="TF-IDF + Logistic Regression")
    ax.bar([i + width / 2 for i in x], transformer_scores, width, label="DistilBERT (fine-tuned)")
    for i, (b, t) in enumerate(zip(baseline_scores, transformer_scores)):
        ax.text(i - width / 2, b + 0.01, f"{b:.3f}", ha="center")
        ax.text(i + width / 2, t + 0.01, f"{t:.3f}", ha="center")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_title("Held-out test set: baseline vs. DistilBERT")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    log = pd.read_csv(REPORTS / "transformer_training_log.csv")
    plot_training_curves(log)
    plot_model_comparison()
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
