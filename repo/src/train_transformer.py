"""
train_transformer.py  (single-file run: train, resume, select checkpoint, evaluate)
-----------------------------------------------------------------------------------
Deep learning model: fine-tunes a pretrained DistilBERT model for paper topic
(primary_category) classification.

Data protocol (see splits.py):
    - train:      used to fit the model
    - validation: used for early stopping and best-checkpoint selection (macro F1)
    - test:       scored ONCE, after training, for the reported results

Project elements covered: MODEL/PIPELINE DESIGN AND BUILDING, MODEL TRAINING,
MODEL OPTIMIZATION (TrainingArguments hyperparameters, selected on validation),
MODEL ANALYSIS (evaluation on the held-out test split).

Behaviour (safe to re-run after a Colab disconnect):
    1. If a finished model is already saved in --out-dir, training is skipped.
    2. Otherwise training starts, or resumes from the newest checkpoint that
       contains model weights (checkpoints are written after every epoch).
    3. The best model (by validation macro F1) is scored on the test split.
       Outputs: reports/transformer_metrics_<tag>.json and reports/transformer_report_<tag>.txt

Hyperparameter sweep (run one line per setting, each in its own out-dir, on a GPU):
    python src/train_transformer.py --lr 1e-5 --out-dir reports/transformer_lr1e-5 --tag lr1e-5
    python src/train_transformer.py --lr 2e-5 --out-dir reports/transformer_lr2e-5 --tag lr2e-5
    python src/train_transformer.py --lr 3e-5 --out-dir reports/transformer_lr3e-5 --tag lr3e-5
    Choose the setting with the best validation macro F1, then report its test score.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from splits import describe_splits, make_splits

MODEL_NAME = "distilbert-base-uncased"  # small, fast pretrained transformer -- fits a free Colab GPU


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": (preds == labels).mean(),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def has_weights(folder: Path) -> bool:
    """True if a folder holds a usable model (incomplete checkpoints crash the Trainer on resume)."""
    return (folder / "model.safetensors").exists() or (folder / "pytorch_model.bin").exists()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/arxiv_clean.csv")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--out-dir", type=str, default="reports/transformer_model")
    parser.add_argument("--tag", type=str, default="tuned",
                        help="Suffix for the output files, e.g. reports/transformer_metrics_<tag>.json")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Data: same split and label encoding every run ----
    df = pd.read_csv(args.data)
    df["text"] = df["title"].fillna("") + " " + df["abstract"].fillna("")
    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["primary_category"])
    num_labels = df["label"].nunique()

    train_idx, val_idx, test_idx = make_splits(df)
    sizes = describe_splits(df, train_idx, val_idx, test_idx)
    print("Split sizes:", sizes)

    cols = ["text", "label"]
    train_ds = Dataset.from_pandas(df.loc[train_idx, cols].reset_index(drop=True))
    val_ds = Dataset.from_pandas(df.loc[val_idx, cols].reset_index(drop=True))
    test_ds = Dataset.from_pandas(df.loc[test_idx, cols].reset_index(drop=True))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # ---- Training arguments (hyperparameters) ----
    # - Validation macro F1 drives early stopping and checkpoint selection.
    # - The test split is not passed to the Trainer at any point.
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=50,
        save_total_limit=2,  # keep only the 2 newest checkpoints to save Drive space
        report_to="none",
    )

    # ---- Model: reuse a finished model if one is saved, otherwise train / resume ----
    finished = (out_dir / "config.json").exists() and has_weights(out_dir)
    if finished:
        print(f"Finished model found in {out_dir}; skipping training.")
        model = AutoModelForSequenceClassification.from_pretrained(out_dir)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,  # validation, NOT test
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    best_val_f1 = None
    if not finished:
        print(f"Fine-tuning {MODEL_NAME} on {len(train_ds):,} examples "
              f"({'GPU' if torch.cuda.is_available() else 'CPU - will be slow'})...")
        checkpoints = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        valid = [c for c in checkpoints if has_weights(c)]
        if valid:
            print(f"Resuming from valid checkpoint: {valid[-1].name}")
            trainer.train(resume_from_checkpoint=str(valid[-1]))
        elif checkpoints:
            # Checkpoints exist but none has weights. Do NOT silently retrain from scratch
            # (that would take hours on CPU). Stop and let the user inspect the folder.
            raise RuntimeError(
                f"Checkpoints found in {out_dir} but none contains model weights: "
                f"{[c.name for c in checkpoints]}. Check the folder contents on Drive "
                f"(each checkpoint should contain model.safetensors)."
            )
        else:
            trainer.train()

        # load_best_model_at_end=True, so trainer.model now holds the best (by validation F1) weights.
        best_val_f1 = trainer.state.best_metric
        trainer.save_model(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        print(f"Training finished. Best model saved to {out_dir}. Best validation macro F1: {best_val_f1}")

    # ---- Final evaluation: test split, scored once ----
    print(f"Evaluating on {len(test_ds):,} held-out test examples...")
    logits = trainer.predict(test_ds).predictions
    y_true = test_ds["label"]
    y_pred = np.argmax(logits, axis=1)

    class_names = label_encoder.classes_
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report_text = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True
    )

    print(report_text)
    print(f"Test accuracy: {accuracy:.4f}   Test macro F1: {macro_f1:.4f}")

    Path("reports").mkdir(exist_ok=True)
    metrics_path = Path(f"reports/transformer_metrics_{args.tag}.json")
    report_path = Path(f"reports/transformer_report_{args.tag}.txt")
    with open(metrics_path, "w") as f:
        json.dump({
            "tag": args.tag,
            "learning_rate": args.lr,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "weight_decay": args.weight_decay,
            "splits": sizes,
            "validation_macro_f1": best_val_f1,
            "accuracy": float(accuracy),
            "macro_f1": float(macro_f1),
            "report": report_dict,
        }, f, indent=2)
    with open(report_path, "w") as f:
        f.write(report_text)
    print(f"Saved {metrics_path} and {report_path}")


if __name__ == "__main__":
    main()
