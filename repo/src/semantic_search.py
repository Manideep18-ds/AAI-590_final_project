"""
semantic_search.py
-------------------
Builds a semantic (meaning-based) search index over paper abstracts using a
pretrained sentence-transformer, so users can query by topic/idea rather
than exact keywords. This is the "complete pipeline" element that goes
beyond plain classification: classification tags each paper, and search
lets an end user actually retrieve relevant papers.

Project element covered: MODEL/PIPELINE ANALYSIS AND DISCUSSION (demo use case).

Usage:
    python src/semantic_search.py --data data/arxiv_clean.csv --query "graph neural networks for molecules"
"""

import argparse

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util


def build_index(df: pd.DataFrame, model: SentenceTransformer):
    # One text per paper: the title, a full stop, then the abstract.
    texts = (df["title"].fillna("") + ". " + df["abstract"].fillna("")).tolist()
    # Encode every paper once into a fixed-length vector (the "index").
    # convert_to_tensor keeps the vectors on the GPU if one is available.
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_tensor=True)
    return embeddings


def search(query: str, df: pd.DataFrame, embeddings, model: SentenceTransformer, top_k: int = 5):
    # Encode the query with the same model, so query and papers share one vector space.
    query_emb = model.encode(query, convert_to_tensor=True)
    # Cosine similarity between the query and every paper (higher = closer in meaning).
    scores = util.cos_sim(query_emb, embeddings)[0].cpu().numpy()
    # Indices of the top_k most similar papers, best first.
    top_idx = np.argsort(scores)[::-1][:top_k]
    results = df.iloc[top_idx].copy()
    results["similarity"] = scores[top_idx]
    return results[["title", "primary_category", "similarity"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/arxiv_clean.csv")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    model = SentenceTransformer("all-MiniLM-L6-v2")  # small, fast pretrained embedding model

    print("Building semantic index over abstracts (one-time cost per session)...")
    embeddings = build_index(df, model)

    results = search(args.query, df, embeddings, model, top_k=args.top_k)
    print(f"\nTop {args.top_k} results for query: '{args.query}'\n")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
