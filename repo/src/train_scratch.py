"""
train_scratch.py
----------------
Deep learning model BUILT FROM SCRATCH: a bidirectional LSTM text classifier whose
word embeddings and weights start from random values. No pretrained weights are used.

Why: the course asks for a neural network that is built and trained by the team.
The DistilBERT model (train_transformer.py) is fine-tuned from pretrained weights,
so this script supplies the from-scratch model.

Data protocol (see splits.py):
    - train:      fits the weights
    - validation: early stopping, and selection among the hyperparameter settings in GRID
    - test:       scored ONCE, using the selected setting

Architecture:
    token ids -> learned embedding (EMBED_DIM) -> dropout -> BiLSTM (hidden units per direction)
              -> mean over real (non-padding) tokens -> dropout -> linear layer -> 10 classes
    Loss: cross-entropy (class-weighted by default, matching the baseline's balanced weights).
    Optimizer: Adam, gradient-norm clipping at 1.0.

Project elements covered: MODEL/PIPELINE DESIGN AND BUILDING (from scratch),
MODEL TRAINING, MODEL OPTIMIZATION (grid search on validation), MODEL ANALYSIS (test).

Usage (CPU is fine; a GPU is faster):
    python src/train_scratch.py --data data/arxiv_clean.csv
Outputs: reports/scratch_metrics_<tag>.json and reports/scratch_report_<tag>.txt
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from splits import describe_splits, make_splits

SEED = 42
MAX_LEN = 256            # tokens kept per paper (title + abstract)
MAX_VOCAB = 30_000       # most frequent training tokens kept
MIN_COUNT = 2            # tokens seen fewer times in training become <unk>
EMBED_DIM = 128
TOKEN_RE = re.compile(r"[a-z][a-z0-9'\-]+")

# Hyperparameter search space (scored on validation only).
GRID = [
    {"hidden": h, "dropout": d, "lr": lr}
    for h in (128, 256)
    for d in (0.3, 0.5)
    for lr in (1e-3, 3e-3)
]


# ---------------------------------------------------------------- text -> ids
def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())[:MAX_LEN]


def build_vocab(texts):
    """Vocabulary from TRAINING text only. Index 0 = padding, 1 = unknown word."""
    counts = Counter(tok for t in texts for tok in tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, c in counts.most_common(MAX_VOCAB):
        if c < MIN_COUNT:
            break
        vocab[tok] = len(vocab)
    return vocab


def encode(texts, vocab):
    out = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [vocab.get(tok, 1) for tok in tokenize(t)] or [1]
        out[i, :len(ids)] = ids
    return out


# ---------------------------------------------------------------- model
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim, hidden, dropout):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_classes)

    def forward(self, x):
        lengths = (x != 0).sum(dim=1).clamp(min=1).cpu()
        emb = self.dropout(self.embed(x))
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (x != 0).unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # mean over real tokens
        return self.fc(self.dropout(pooled))


@torch.no_grad()
def predict_logits(model, X, device, batch_size=256):
    model.eval()
    chunks = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        chunks.append(model(xb).cpu().numpy())
    return np.concatenate(chunks)


# ---------------------------------------------------------------- training
def train_one_setting(cfg, args, vocab_size, n_classes, Xtr, ytr, Xva, yva, class_w, device):
    """Train one hyperparameter setting. Keep the epoch with the best validation macro F1."""
    torch.manual_seed(SEED)
    model = BiLSTMClassifier(vocab_size, n_classes, EMBED_DIM,
                             cfg["hidden"], cfg["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.CrossEntropyLoss(weight=class_w.to(device) if class_w is not None else None)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
        batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )

    best = {"val_macro_f1": -1.0, "epoch": 0, "state": None}
    history, stale = [], 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        preds = predict_logits(model, Xva, device).argmax(axis=1)
        val_f1 = f1_score(yva, preds, average="macro")
        val_acc = accuracy_score(yva, preds)
        history.append({"epoch": epoch, "val_macro_f1": float(val_f1), "val_accuracy": float(val_acc)})
        print(f"    epoch {epoch}: val macro F1 {val_f1:.4f}  val accuracy {val_acc:.4f}")

        if val_f1 > best["val_macro_f1"]:
            best = {"val_macro_f1": float(val_f1), "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"    early stop after epoch {epoch} (no validation gain for {args.patience} epochs)")
                break
    return best, history


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/arxiv_clean.csv")
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-class-weight", action="store_true",
                        help="Use unweighted cross-entropy (default: balanced weights).")
    parser.add_argument("--tag", type=str, default="scratch")
    parser.add_argument("--save-model", action="store_true",
                        help="Save the selected weights to reports/scratch_model_<tag>.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df = pd.read_csv(args.data)
    df["text"] = df["title"].fillna("") + " " + df["abstract"].fillna("")
    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["primary_category"])
    n_classes = df["label"].nunique()

    train_idx, val_idx, test_idx = make_splits(df)
    sizes = describe_splits(df, train_idx, val_idx, test_idx)
    print("Split sizes:", sizes)

    tr_texts = df.loc[train_idx, "text"].tolist()
    va_texts = df.loc[val_idx, "text"].tolist()
    te_texts = df.loc[test_idx, "text"].tolist()
    ytr = df.loc[train_idx, "label"].to_numpy()
    yva = df.loc[val_idx, "label"].to_numpy()
    yte = df.loc[test_idx, "label"].to_numpy()

    vocab = build_vocab(tr_texts)                       # training text only
    Xtr, Xva, Xte = encode(tr_texts, vocab), encode(va_texts, vocab), encode(te_texts, vocab)
    print(f"Vocabulary: {len(vocab):,} tokens (from training split)")

    class_w = None
    if not args.no_class_weight:
        class_w = torch.tensor(
            compute_class_weight("balanced", classes=np.arange(n_classes), y=ytr),
            dtype=torch.float32)

    # ---- Hyperparameter search (validation only) ----
    search, best_cfg, best_overall = [], None, None
    for cfg in GRID:
        print(f"Setting {cfg}")
        best, history = train_one_setting(cfg, args, len(vocab), n_classes,
                                          Xtr, ytr, Xva, yva, class_w, device)
        search.append({**cfg, "best_epoch": best["epoch"],
                       "val_macro_f1": best["val_macro_f1"], "history": history})
        if best_overall is None or best["val_macro_f1"] > best_overall["val_macro_f1"]:
            best_overall, best_cfg = best, cfg

    print(f"Selected on validation: {best_cfg} (val macro F1 {best_overall['val_macro_f1']:.4f}, "
          f"epoch {best_overall['epoch']})")

    # ---- Final evaluation: rebuild the selected model and score the test split once ----
    selected = BiLSTMClassifier(len(vocab), n_classes, EMBED_DIM,
                                best_cfg["hidden"], best_cfg["dropout"]).to(device)
    selected.load_state_dict(best_overall["state"])
    test_pred = predict_logits(selected, Xte, device).argmax(axis=1)

    names = label_encoder.classes_
    accuracy = accuracy_score(yte, test_pred)
    macro_f1 = f1_score(yte, test_pred, average="macro")
    report_text = classification_report(yte, test_pred, target_names=names, zero_division=0)
    report_dict = classification_report(yte, test_pred, target_names=names,
                                        zero_division=0, output_dict=True)
    print(report_text)
    print(f"Test accuracy: {accuracy:.4f}   Test macro F1: {macro_f1:.4f}")

    Path("reports").mkdir(exist_ok=True)
    with open(f"reports/scratch_metrics_{args.tag}.json", "w") as f:
        json.dump({
            "model": "BiLSTM built from scratch (no pretrained weights)",
            "splits": sizes,
            "vocab_size": len(vocab),
            "embed_dim": EMBED_DIM,
            "max_len": MAX_LEN,
            "class_weighted_loss": class_w is not None,
            "search_space": GRID,
            "search_results": search,
            "selected_setting": best_cfg,
            "selected_best_epoch": best_overall["epoch"],
            "validation_macro_f1": best_overall["val_macro_f1"],
            "accuracy": float(accuracy),
            "macro_f1": float(macro_f1),
            "report": report_dict,
        }, f, indent=2)
    with open(f"reports/scratch_report_{args.tag}.txt", "w") as f:
        f.write(report_text)
    if args.save_model:
        torch.save({"state": best_overall["state"], "vocab": vocab, "setting": best_cfg},
                   f"reports/scratch_model_{args.tag}.pt")
    print(f"Saved reports/scratch_metrics_{args.tag}.json and reports/scratch_report_{args.tag}.txt")


if __name__ == "__main__":
    main()
