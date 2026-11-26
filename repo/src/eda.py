"""
eda.py
------
Exploratory Data Analysis on the cleaned arXiv sample.

Project element covered: EXPLORATORY DATA ANALYSIS.

Produces:
    - Class distribution bar chart (reports/figures/category_distribution.png)
    - Abstract length distribution (reports/figures/abstract_length_hist.png)
    - Papers-per-year trend (reports/figures/papers_per_year.png)
    - Top unigrams/bigrams per category (printed + saved to reports/top_terms.csv)

Usage:
    python src/eda.py --data data/arxiv_clean.csv --fig-dir reports/figures
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer

sns.set_theme(style="whitegrid")


def plot_category_distribution(df: pd.DataFrame, fig_dir: Path):
    plt.figure(figsize=(8, 5))
    order = df["primary_category"].value_counts().index
    sns.countplot(data=df, y="primary_category", order=order)
    plt.title("Paper Count by Primary Category")
    plt.xlabel("Number of Papers")
    plt.ylabel("Primary Category")
    plt.tight_layout()
    plt.savefig(fig_dir / "category_distribution.png", dpi=150)
    plt.close()


def plot_abstract_length(df: pd.DataFrame, fig_dir: Path):
    df = df.copy()
    df["abstract_word_count"] = df["abstract"].str.split().apply(len)
    plt.figure(figsize=(8, 5))
    sns.histplot(df["abstract_word_count"], bins=50, kde=True)
    plt.title("Distribution of Abstract Lengths (word count)")
    plt.xlabel("Words per abstract")
    plt.tight_layout()
    plt.savefig(fig_dir / "abstract_length_hist.png", dpi=150)
    plt.close()
    print(df["abstract_word_count"].describe())


def plot_papers_per_year(df: pd.DataFrame, fig_dir: Path):
    yearly = df["year"].value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    yearly.plot(kind="line", marker="o")
    plt.title("Sampled Papers per Year")
    plt.xlabel("Year")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(fig_dir / "papers_per_year.png", dpi=150)
    plt.close()


def top_terms_per_category(df: pd.DataFrame, out_csv: Path, top_n: int = 15):
    """Find the most distinctive unigrams/bigrams per category using simple count vectorization."""
    rows = []
    for cat, group in df.groupby("primary_category"):
        vec = CountVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2000)
        X = vec.fit_transform(group["abstract"])
        freqs = np.asarray(X.sum(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        top_idx = freqs.argsort()[::-1][:top_n]
        for idx in top_idx:
            rows.append({"category": cat, "term": terms[idx], "count": int(freqs[idx])})
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved top terms per category to {out_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/arxiv_clean.csv")
    parser.add_argument("--fig-dir", type=str, default="reports/figures")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(df):,} rows.")
    print(df["primary_category"].value_counts())

    plot_category_distribution(df, fig_dir)
    plot_abstract_length(df, fig_dir)
    plot_papers_per_year(df, fig_dir)
    top_terms_per_category(df, Path("reports/top_terms.csv"))


if __name__ == "__main__":
    main()
