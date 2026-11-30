"""
make_report_figures.py
----------------------
Draws the report figures for Weeks 5 and 6 from the numbers in the project.

Figures (written to reports/figures/report/):
    fig_4_1_pipeline.png       Pipeline overview (diagram)              Week 5, Figure 4.1
    fig_4_2_distilbert.png     DistilBERT fine-tuning setup (diagram)   Week 5, Figure 4.2
    fig_4_3_bilstm.png         BiLSTM built from scratch (diagram)      Week 5, Figure 4.3
    fig_5_1_per_group_f1.png   Per-group test F1, three models          Week 6, Figure 5.1
    fig_5_2_training.png       Validation macro F1 by epoch             Week 6, Figure 5.2

Colours: the first three categorical slots of the validated palette in
dataviz/references/palette.md (blue = DistilBERT, orange = baseline, aqua = BiLSTM).

The numbers below are copied from the notebook outputs and the saved JSON files.
Per-group F1 values are the two-decimal values printed in the notebook.

Usage:
    python src/make_report_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path("reports/figures/report")

# Palette slots 1-3 (light mode, validated for all pairs)
C_DISTILBERT = "#257de0"
C_BASELINE = "#f47230"
C_BILSTM = "#00b894"
TEXT = "#191919"
MUTED = "#666666"
BOX_FILL = "#f5f5f5"
BOX_EDGE = "#b8b8b8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#b8b8b8",
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------- diagram helpers
def box(ax, x, y, w, h, title, body="", accent=False):
    edge = C_DISTILBERT if accent else BOX_EDGE
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=1.6 if accent else 1.0, edgecolor=edge, facecolor=BOX_FILL))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=TEXT)
    if body:
        ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=9, color=MUTED, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.1, shrinkA=0, shrinkB=0))


def diagram_axes(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(-0.1, width + 0.3)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT / name)


# ---------------------------------------------------------------- Figure 4.1: pipeline
def fig_pipeline():
    fig, ax = diagram_axes(13, 7.6)

    box(ax, 0.2, 5.9, 2.9, 1.2, "arXiv metadata", "First 400,000 records\nscanned; 527 duplicates removed")
    box(ax, 3.7, 5.9, 2.9, 1.2, "Cleaning and sampling", "LaTeX removed; one primary\ngroup per paper; 29,994 papers")
    box(ax, 7.2, 5.9, 5.6, 1.2, "Stratified split (seed 42)",
        "Train 21,595   |   Validation 2,400   |   Test 5,999\nValidation chooses settings; test is scored once")
    arrow(ax, 3.1, 6.5, 3.7, 6.5)
    arrow(ax, 6.6, 6.5, 7.2, 6.5)

    models = [
        (0.2, "TF-IDF + logistic regression", "Baseline, classical ML\n12 settings", C_BASELINE, "Test macro F1 0.6745"),
        (4.65, "BiLSTM built from scratch", "Random weights, no pretraining\n8 settings", C_BILSTM, "Test macro F1 0.6577"),
        (9.1, "DistilBERT, fine-tuned", "Pretrained, 6 layers, 10-way head\n3 learning rates (main model)", C_DISTILBERT, "Test macro F1 0.6870"),
    ]
    # Bus line from the split box to the three models
    ax.plot([10.0, 10.0], [5.9, 5.4], color="#666666", lw=1.1)
    ax.plot([2.1, 11.0], [5.4, 5.4], color="#666666", lw=1.1)
    for x, title, body, colour, result in models:
        arrow(ax, x + 1.9, 5.4, x + 1.9, 4.6)
        box(ax, x, 3.1, 3.8, 1.5, title, body, accent=(colour == C_DISTILBERT))
        ax.add_patch(plt.Rectangle((x, 3.1), 0.12, 1.5, color=colour, zorder=3))
        box(ax, x, 1.0, 3.8, 1.1, "Result (test set, n = 5,999)", result)
        arrow(ax, x + 1.9, 3.1, x + 1.9, 2.1)

    # Semantic search side branch
    box(ax, 0.2, -0.6, 8.6, 1.0, "Semantic search (separate component)",
        "all-MiniLM-L6-v2 embeddings; query ranked by cosine similarity; top 5 returned")

    ax.set_ylim(-0.8, 7.7)
    save(fig, "fig_4_1_pipeline.png")


# ---------------------------------------------------------------- Figure 4.2: DistilBERT
def fig_distilbert():
    fig, ax = diagram_axes(8.5, 9.6)
    steps = [
        ("Input", "Title + abstract, truncated to 256 tokens (21.1% of inputs are cut)"),
        ("WordPiece tokenizer", "distilbert-base-uncased vocabulary"),
        ("6 transformer layers (pretrained)", "Self-attention and feed-forward blocks; all weights updated"),
        ("Classification head (new)", "Linear layer to 10 subject groups"),
        ("Cross-entropy loss", "Unweighted; compared with the balanced-weight baselines"),
        ("AdamW optimizer", "Weight decay 0.01; batch 16; linear learning-rate decay; 3 epochs"),
    ]
    y = 8.3
    for i, (title, body) in enumerate(steps):
        accent = i in (2, 3)
        box(ax, 0.6, y - 1.05, 7.3, 1.05, title, body, accent=accent)
        if i < len(steps) - 1:
            arrow(ax, 4.25, y - 1.05, 4.25, y - 1.35)
        y -= 1.35
    ax.text(4.25, 0.05, "Learning rate chosen on validation from 1e-5, 2e-5, 3e-5 (main model: 3e-5)",
            ha="center", fontsize=9, color=MUTED)
    ax.set_ylim(0.3, 9.6)
    save(fig, "fig_4_2_distilbert.png")


# ---------------------------------------------------------------- Figure 4.3: BiLSTM
def fig_bilstm():
    fig, ax = diagram_axes(8.5, 9.6)
    steps = [
        ("Input", "Title + abstract, lowercased words, up to 256 tokens"),
        ("Vocabulary and embedding", "30,002 words from training data; 128-dim learned embeddings"),
        ("Bidirectional LSTM", "Hidden 256 per direction (forward and backward); padding skipped"),
        ("Mean pooling", "Average over real (non-padding) positions"),
        ("Dropout and linear layer", "Dropout 0.3; linear layer to 10 subject groups"),
        ("Class-weighted cross-entropy", "Balanced weights; Adam, learning rate 3e-3; batch 64; clip 1.0"),
    ]
    y = 8.3
    for i, (title, body) in enumerate(steps):
        accent = i == 2
        box(ax, 0.6, y - 1.05, 7.3, 1.05, title, body, accent=accent)
        if i < len(steps) - 1:
            arrow(ax, 4.25, y - 1.05, 4.25, y - 1.35)
        y -= 1.35
    ax.text(4.25, 0.05, "Hyperparameters chosen on validation from 8 settings (selected: hidden 256, dropout 0.3, learning rate 3e-3)",
            ha="center", fontsize=8.5, color=MUTED)
    ax.set_ylim(0.3, 9.6)
    save(fig, "fig_4_3_bilstm.png")


# ---------------------------------------------------------------- Figure 5.1: per-group F1
def fig_per_group():
    groups = ["astro-ph (979)", "cond-mat (949)", "cs (502)", "eess (6)", "math (1,357)",
              "other (1,617)", "physics (426)", "q-bio (68)", "q-fin (34)", "stat (61)"]
    baseline = [0.94, 0.86, 0.81, 0.00, 0.88, 0.86, 0.60, 0.63, 0.68, 0.48]
    bilstm = [0.94, 0.84, 0.80, 0.11, 0.87, 0.84, 0.53, 0.61, 0.59, 0.45]
    distil = [0.95, 0.86, 0.84, 0.00, 0.89, 0.86, 0.59, 0.67, 0.69, 0.52]

    fig, ax = plt.subplots(figsize=(9, 6.2))
    y = list(range(len(groups)))
    h = 0.26
    ax.barh([i - h for i in y], baseline, height=h, color=C_BASELINE, label="TF-IDF + logistic regression")
    ax.barh(y, bilstm, height=h, color=C_BILSTM, label="BiLSTM from scratch")
    ax.barh([i + h for i in y], distil, height=h, color=C_DISTILBERT, label="DistilBERT (main model)")
    ax.set_yticks(y)
    ax.set_yticklabels(groups)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Test F1 score")
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=9)
    ax.text(0.01, -0.12, "eess has 6 test papers: the BiLSTM value (0.11) is based on very few papers.",
            transform=ax.transAxes, fontsize=8.5, color=MUTED)
    save(fig, "fig_5_1_per_group_f1.png")


# ---------------------------------------------------------------- Figure 5.2: training
def fig_training():
    # BiLSTM: selected setting (hidden 256, dropout 0.3, lr 3e-3), validation macro F1 by epoch
    bilstm_epochs = list(range(1, 10))
    bilstm_f1 = [0.4936, 0.6183, 0.6318, 0.6651, 0.6690, 0.6800, 0.6805, 0.6592, 0.6791]
    # DistilBERT: learning rate 2e-5, validation macro F1 by epoch (per-epoch values from the saved trainer state)
    distil_epochs = [1, 2, 3]
    distil_f1 = [0.6760, 0.6868, 0.6830]

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    a.plot(bilstm_epochs, bilstm_f1, marker="o", color=C_BILSTM, linewidth=1.8, markersize=5)
    a.axvline(7, color="#999999", linestyle=":", linewidth=1)
    a.text(7.1, 0.47, "best epoch (7)", fontsize=8.5, color=MUTED)
    a.set_title("BiLSTM from scratch (selected setting)", loc="left", fontsize=10, color=TEXT)
    a.set_xlabel("Epoch")
    a.set_ylabel("Validation macro F1")
    a.set_xticks(bilstm_epochs)
    a.grid(axis="y", color="#e5e5e5", linewidth=0.8)

    b.plot(distil_epochs, distil_f1, marker="o", color=C_DISTILBERT, linewidth=1.8, markersize=6)
    b.axvline(2, color="#999999", linestyle=":", linewidth=1)
    b.text(2.05, 0.672, "best epoch (2)", fontsize=8.5, color=MUTED)
    b.set_title("DistilBERT, learning rate 2e-5", loc="left", fontsize=10, color=TEXT)
    b.set_xlabel("Epoch")
    b.set_xticks(distil_epochs)
    b.grid(axis="y", color="#e5e5e5", linewidth=0.8)

    a.set_ylim(0.45, 0.72)
    fig.tight_layout()
    save(fig, "fig_5_2_training.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_distilbert()
    fig_bilstm()
    fig_per_group()
    fig_training()
