"""
data_prep.py
------------
Downloads a sample of the arXiv metadata dataset (Kaggle: Cornell-University/arxiv)
and prepares a clean, model-ready CSV for topic classification + semantic search.

Project element covered: DATA CLEANING.

Usage (Colab or local):
    python src/data_prep.py --n-samples 30000 --out data/arxiv_clean.csv

Approach:
    1. Download the full arXiv metadata snapshot (json lines, ~1.7M records) via kagglehub.
    2. Stream-read it (it's too large to load fully in memory on Colab's free tier).
    3. Keep only records with >=1 category tag and non-empty abstract/title.
    4. Collapse each paper's category list down to its primary top-level category
       (e.g. "cs.CL" -> "cs") to create a manageable multi-class / multi-label target.
    5. Drop duplicates, strip LaTeX/whitespace noise from abstracts.
    6. Randomly subsample to `n_samples` rows, stratified by primary category where possible,
       so the whole pipeline fits comfortably in a free Colab session.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

# Top-level arXiv category prefixes we keep as target labels.
# (Anything else gets grouped into "other" so rare categories don't blow up the label space.)
KEEP_PRIMARY_CATEGORIES = {
    "cs", "math", "physics", "astro-ph", "cond-mat", "eess",
    "stat", "q-bio", "q-fin", "econ",
}


def clean_text(text: str) -> str:
    """Remove LaTeX markup, excess whitespace, and newline noise from abstract/title text."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\$[^$]*\$", " ", text)       # inline LaTeX math
    text = re.sub(r"\\[a-zA-Z]+\{[^}]*\}", " ", text)  # LaTeX commands like \textbf{...}
    text = re.sub(r"\s+", " ", text)             # collapse whitespace/newlines
    return text.strip()


def primary_category(categories_field: str) -> str:
    """Take the first listed category (e.g. 'cs.CL math.AG') and map to its top-level prefix."""
    if not categories_field:
        return "other"
    first = categories_field.split()[0]
    prefix = first.split(".")[0]
    return prefix if prefix in KEEP_PRIMARY_CATEGORIES else "other"


def stream_load_and_filter(raw_path: Path, max_scan: int = 400_000) -> pd.DataFrame:
    """
    Stream the arXiv metadata JSON-lines file and keep only usable rows.
    max_scan caps how many raw lines we read before stopping -- the full file
    has ~1.7M lines, but scanning this many already gives a diverse sample
    across categories without reading the whole multi-GB file.
    """
    records = []
    with open(raw_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_scan:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            title = rec.get("title", "")
            abstract = rec.get("abstract", "")
            categories = rec.get("categories", "")
            if not title or not abstract or not categories:
                continue
            records.append({
                "id": rec.get("id"),
                "title": clean_text(title),
                "abstract": clean_text(abstract),
                "categories_raw": categories,
                "primary_category": primary_category(categories),
                "year": (rec.get("update_date") or "")[:4],
            })
    return pd.DataFrame.from_records(records)


def main():
    parser = argparse.ArgumentParser(description="Download + clean arXiv metadata sample.")
    parser.add_argument("--n-samples", type=int, default=30_000,
                         help="Final number of rows to keep after cleaning/stratified sampling.")
    parser.add_argument("--out", type=str, default="data/arxiv_clean.csv")
    parser.add_argument("--raw-jsonl", type=str, default=None,
                         help="Path to an already-downloaded arxiv-metadata-oai-snapshot.json. "
                              "If omitted, attempts to download via kagglehub.")
    args = parser.parse_args()

    if args.raw_jsonl:
        raw_path = Path(args.raw_jsonl)
    else:
        # Downloads the dataset to a local cache dir and returns its path.
        import kagglehub
        dataset_dir = kagglehub.dataset_download("Cornell-University/arxiv")
        raw_path = next(Path(dataset_dir).glob("*.json"))
        print(f"Downloaded dataset to: {raw_path}")

    print("Streaming + cleaning raw records (this may take a minute)...")
    df = stream_load_and_filter(raw_path)
    print(f"Kept {len(df):,} usable records after basic filtering.")

    # Drop exact duplicate abstracts (reprints / near-duplicate preprints).
    df = df.drop_duplicates(subset="abstract")

    # Stratified subsample so every top-level category keeps roughly its natural proportion,
    # but the whole dataset is small enough to fine-tune a transformer on in Colab.
    if len(df) > args.n_samples:
        df = (
            df.groupby("primary_category", group_keys=False)
              .apply(lambda g: g.sample(
                  n=max(1, int(len(g) / len(df) * args.n_samples)),
                  random_state=42))
              .reset_index(drop=True)
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df):,} cleaned rows to {out_path}")
    print(df["primary_category"].value_counts())


if __name__ == "__main__":
    main()
