"""
eda.py
------
Exploratory Data Analysis on the cleaned arXiv sample.

Project element covered: EXPLORATORY DATA ANALYSIS.

Produces:
    - Class distribution bar chart          (reports/figures/category_distribution.png)
    - Abstract length distribution          (reports/figures/abstract_length_hist.png)
    - Abstract length by subject group      (reports/figures/abstract_length_by_group.png)  [Figure 2.4]
    - Papers-per-year trend                 (reports/figures/papers_per_year.png)
    - Kruskal-Wallis test of length by group (printed: H, p, epsilon-squared)
    - Top terms per category by raw count   (reports/top_terms.csv)                          [Table 2.5]
    - Distinctive terms per group, log-odds (reports/distinctive_terms_logodds.csv)         [Table 2.4]

Stop words: English stop words plus a short list of generic academic words (EXTRA_STOP_WORDS).

Usage:
    python src/eda.py --data data/arxiv_clean.csv --fig-dir reports/figures
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

sns.set_theme(style="whitegrid")

# Generic academic words that appear in almost every field and say little about the group.
EXTRA_STOP_WORDS = {
    "based", "space", "paper", "problem", "propose", "proposed", "results", "result",
    "show", "shown", "shows", "study", "approach", "method", "methods", "using", "use",
    "used", "also", "new", "given", "present", "presented", "work", "novel", "obtain",
    "obtained", "consider", "considered", "example", "case", "general", "various",
}
STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS) | EXTRA_STOP_WORDS)


def add_word_count(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["abstract_word_count"] = df["abstract"].str.split().apply(len)
    return df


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
    df = add_word_count(df)
    plt.figure(figsize=(8, 5))
    sns.histplot(df["abstract_word_count"], bins=50, kde=True)
    plt.title("Distribution of Abstract Lengths (word count)")
    plt.xlabel("Words per abstract")
    plt.tight_layout()
    plt.savefig(fig_dir / "abstract_length_hist.png", dpi=150)
    plt.close()
    print(df["abstract_word_count"].describe())


def plot_length_by_group(df: pd.DataFrame, fig_dir: Path):
    """Figure 2.4: abstract length by group, with the Kruskal-Wallis test used in the report."""
    df = add_word_count(df)
    order = df.groupby("primary_category")["abstract_word_count"].median().sort_values().index
    samples = [df.loc[df["primary_category"] == g, "abstract_word_count"].to_numpy() for g in order]
    H, p = kruskal(*samples)
    n = len(df)
    eps2 = H / (n - 1)  # epsilon-squared for Kruskal-Wallis: H / (n - 1)
    print(f"Kruskal-Wallis H({len(order) - 1}) = {H:,.1f}, p = {p:.3g}, epsilon^2 = {eps2:.3f}")

    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="primary_category", y="abstract_word_count", order=order, showfliers=False)
    plt.title(f"Abstract length by primary group (Kruskal-Wallis H({len(order) - 1}) = {H:,.1f}, p < .001)")
    plt.xlabel("Primary subject group")
    plt.ylabel("Words per abstract")
    plt.tight_layout()
    plt.savefig(fig_dir / "abstract_length_by_group.png", dpi=150)
    plt.close()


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
    """Table 2.5: most frequent terms per group by raw count, after stop-word removal."""
    rows = []
    for cat, group in df.groupby("primary_category"):
        vec = CountVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2), max_features=2000)
        X = vec.fit_transform(group["abstract"])
        freqs = np.asarray(X.sum(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        top_idx = freqs.argsort()[::-1][:top_n]
        for idx in top_idx:
            rows.append({"category": cat, "term": terms[idx], "count": int(freqs[idx])})
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved top terms per category to {out_csv}")


def distinctive_terms_logodds(df: pd.DataFrame, out_csv: Path, top_n: int = 10,
                              min_count: int = 5, alpha: float = 0.5):
    """Table 2.4: terms that most distinguish each group from the rest, by smoothed log-odds ratio.

    For term t and group g:  log( (c_gt + a) / (N_g - c_gt + a) ) - log( (c_rt + a) / (N_r - c_rt + a) )
    where c is the term count, N the total term count, and "rest" is every other group.
    Only terms seen at least `min_count` times in the group are kept.
    """
    vec = CountVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2), min_df=min_count)
    X = vec.fit_transform(df["abstract"])
    terms = vec.get_feature_names_out()
    groups = df["primary_category"].to_numpy()

    total_counts = np.asarray(X.sum(axis=0)).ravel()
    rows = []
    for g in np.unique(groups):
        mask = groups == g
        c_g = np.asarray(X[mask].sum(axis=0)).ravel()
        c_r = total_counts - c_g
        N_g, N_r = c_g.sum(), c_r.sum()
        lo = np.log((c_g + alpha) / (N_g - c_g + alpha)) - np.log((c_r + alpha) / (N_r - c_r + alpha))
        lo[c_g < min_count] = -np.inf
        for idx in np.argsort(lo)[::-1][:top_n]:
            rows.append({"group": g, "term": terms[idx], "log_odds": round(float(lo[idx]), 3),
                         "count_in_group": int(c_g[idx])})
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved distinctive terms to {out_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/arxiv_clean.csv")
    parser.add_argument("--fig-dir", type=str, default="reports/figures")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    print(f"Loaded {len(df):,} rows.")
    print(df["primary_category"].value_counts())

    plot_category_distribution(df, fig_dir)
    plot_abstract_length(df, fig_dir)
    plot_length_by_group(df, fig_dir)
    plot_papers_per_year(df, fig_dir)
    top_terms_per_category(df, Path("reports/top_terms.csv"))
    distinctive_terms_logodds(df, Path("reports/distinctive_terms_logodds.csv"))


if __name__ == "__main__":
    main()
