"""
train_baseline.py
------------------
Traditional ML baseline: TF-IDF features + Logistic Regression for
primary-category classification, with a hyperparameter search.

Steps:
    1. Split with splits.make_splits (train / validation / test).
    2. For every setting in GRID, fit on the training split and score macro F1
       on the validation split.
    3. Refit the best setting on the training split only and score the test split once.

Writes reports/baseline_tuned_metrics.json (the original reports/baseline_metrics.json
is left untouched so the reported numbers stay reproducible).

Project elements covered: MODEL/PIPELINE DESIGN AND BUILDING, MODEL TRAINING,
MODEL OPTIMIZATION (hyperparameter search on the validation split).

Usage:
    python src/train_baseline.py --data data/arxiv_clean.csv
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

from splits import describe_splits, make_splits

# Search space. The first entry (C=1.0, 20k features, bigrams) is the original baseline.
GRID = [
    {"C": C, "max_features": mf, "ngram_range": ng}
    for C in (0.25, 1.0, 4.0)
    for mf in (20_000, 50_000)
    for ng in ((1, 1), (1, 2))
]


def build_pipeline(params: dict) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=params["max_features"],
            ngram_range=params["ngram_range"],
            stop_words="english",
        )),
        ("clf", LogisticRegression(
            C=params["C"], max_iter=1000, n_jobs=-1, class_weight="balanced",
        )),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/arxiv_clean.csv")
    parser.add_argument("--model-out", type=str, default="reports/baseline_tuned_model.joblib")
    parser.add_argument("--metrics-out", type=str, default="reports/baseline_tuned_metrics.json")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    df["text"] = df["title"].fillna("") + " " + df["abstract"].fillna("")
    y = df["primary_category"]

    train_idx, val_idx, test_idx = make_splits(df)
    sizes = describe_splits(df, train_idx, val_idx, test_idx)
    print("Split sizes:", sizes)

    X_train, y_train = df.loc[train_idx, "text"], y.loc[train_idx]
    X_val, y_val = df.loc[val_idx, "text"], y.loc[val_idx]
    X_test, y_test = df.loc[test_idx, "text"], y.loc[test_idx]

    # ---- Hyperparameter search: judged on the validation split only ----
    search = []
    for params in GRID:
        pipe = build_pipeline(params)
        pipe.fit(X_train, y_train)
        val_f1 = f1_score(y_val, pipe.predict(X_val), average="macro")
        search.append({**params, "ngram_range": list(params["ngram_range"]), "val_macro_f1": float(val_f1)})
        print(f"C={params['C']:<5} features={params['max_features']:<7} "
              f"ngrams={params['ngram_range']}  val macro F1={val_f1:.4f}")

    best = max(search, key=lambda r: r["val_macro_f1"])
    best_params = {"C": best["C"], "max_features": best["max_features"],
                   "ngram_range": tuple(best["ngram_range"])}
    print(f"Best on validation: {best_params} (val macro F1 {best['val_macro_f1']:.4f})")

    # ---- Final model: refit the chosen setting on the training split, score test once ----
    pipeline = build_pipeline(best_params)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print(classification_report(y_test, y_pred))
    print(f"Test macro F1: {macro_f1:.4f}")

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.model_out)

    with open(args.metrics_out, "w") as f:
        json.dump({
            "splits": sizes,
            "search_space": [{**p, "ngram_range": list(p["ngram_range"])} for p in GRID],
            "search_results": search,
            "best_params": {**best_params, "ngram_range": list(best_params["ngram_range"])},
            "validation_macro_f1": best["val_macro_f1"],
            "macro_f1": float(macro_f1),
            "report": report,
        }, f, indent=2)

    print(f"Saved model to {args.model_out} and metrics to {args.metrics_out}")


if __name__ == "__main__":
    main()
