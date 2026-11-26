"""
train_baseline.py
------------------
Traditional ML baseline: TF-IDF features + Logistic Regression for
primary-category classification. This is the "traditional method"
comparison point against the deep learning model in train_transformer.py.

Project elements covered: MODEL/PIPELINE DESIGN AND BUILDING, MODEL TRAINING.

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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/arxiv_clean.csv")
    parser.add_argument("--model-out", type=str, default="reports/baseline_model.joblib")
    parser.add_argument("--metrics-out", type=str, default="reports/baseline_metrics.json")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    # Combine title + abstract as the input text for classification.
    df["text"] = df["title"].fillna("") + " " + df["abstract"].fillna("")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["primary_category"],
        test_size=0.2, random_state=42, stratify=df["primary_category"],
    )

    # Pipeline: TF-IDF (unigrams + bigrams, capped vocab) -> multinomial Logistic Regression.
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20_000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=-1, class_weight="balanced")),
    ])

    print("Training TF-IDF + Logistic Regression baseline...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print(classification_report(y_test, y_pred))
    print(f"Macro F1: {macro_f1:.4f}")

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.model_out)

    with open(args.metrics_out, "w") as f:
        json.dump({"macro_f1": macro_f1, "report": report}, f, indent=2)

    print(f"Saved model to {args.model_out} and metrics to {args.metrics_out}")


if __name__ == "__main__":
    main()
