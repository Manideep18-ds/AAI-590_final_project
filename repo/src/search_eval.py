"""
search_eval.py
--------------
Search evaluation: BM25 keyword baseline vs. meaning-based semantic search (all-MiniLM-L6-v2),
scored by precision@5 over 15 labelled queries.

Two phases, run separately:

  1) rank   -> runs both searches for every query and writes the top 5 results per system
               to reports/search_eval_top5.csv with an empty 'relevant' column.
  2) score  -> reads the judged CSV (relevant = 1 or 0 per row) and reports precision@5
               per query, the mean for each system, and the paired difference.

Usage (from the repo root):
    python src/search_eval.py rank  --data data/arxiv_clean.csv
    python src/search_eval.py score --judged reports/search_eval_top5_judged.csv

Relevance is judged by reading each returned abstract and deciding whether it matches the query.
Judging must be done by the team (or flagged clearly if done by a tool).
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

# 15 test queries, chosen to span the ten subject groups. Edit as needed before running.
QUERIES = [
    "gene expression regulation in cancer cells",
    "convergence of stochastic gradient descent",
    "dark matter halo simulations",
    "superconductivity in layered materials",
    "quantum error correction codes",
    "option pricing with stochastic volatility",
    "false discovery rate in multiple hypothesis testing",
    "control of nonlinear dynamical systems",
    "wireless network resource allocation",
    "Galois representations and modular forms",
    "protein structure prediction",
    "gravitational waves from binary black hole mergers",
    "laser cooling of atoms",
    "transformer language models for text classification",
    "molecular property prediction with neural networks",
]

TOP_K = 5
OUT_DIR = Path('reports')
SEMANTIC_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


def bm25_scores(doc_texts, query, k1=1.5, b=0.75):
    """Okapi BM25 over a fixed corpus. Returns one score per document.

    k1 controls how quickly repeated words stop adding to the score;
    b controls how much longer documents are penalised.
    """
    # Count every word in every document (stop words such as "the" are removed).
    vec = CountVectorizer(stop_words='english')
    tf = vec.fit_transform(doc_texts).tocsc().astype(float)  # rows = papers, columns = words
    n_docs = tf.shape[0]
    doc_len = np.asarray(tf.sum(axis=1)).ravel()   # words per paper
    avg_len = doc_len.mean()                        # average paper length
    # df = number of papers containing each word; idf = how rare the word is (rarer = higher).
    df = np.asarray((tf > 0).sum(axis=0)).ravel()
    idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    vocab = vec.vocabulary_
    scores = np.zeros(n_docs)
    # Add up the contribution of each query word that appears in the vocabulary.
    for term in vec.build_analyzer()(query):
        if term not in vocab:
            continue  # words never seen in the corpus add nothing
        j = vocab[term]
        col = tf[:, j].toarray().ravel()   # how often this word appears in each paper
        # Length normalisation; the np.where guards against division by zero.
        denom = col + k1 * (1 - b + b * doc_len / avg_len)
        scores += idf[j] * (col * (k1 + 1)) / np.where(denom == 0, 1, denom)
    return scores


def top_k(scores, k=TOP_K):
    idx = np.argsort(-scores)[:k]
    return idx, scores[idx]


def run_rank(data_path):
    from sentence_transformers import SentenceTransformer

    df = pd.read_csv(data_path)
    df['text'] = df['title'].fillna('') + ' ' + df['abstract'].fillna('')
    docs = df['text'].tolist()

    print('Encoding corpus with', SEMANTIC_MODEL, '(this takes a few minutes on CPU)...')
    model = SentenceTransformer(SEMANTIC_MODEL)
    corpus_emb = model.encode(docs, batch_size=128, normalize_embeddings=True, show_progress_bar=True)

    rows = []
    for qi, query in enumerate(QUERIES, start=1):
        # Keyword baseline (BM25)
        b_idx, b_scores = top_k(bm25_scores(docs, query))
        # Meaning-based search (cosine similarity on normalised embeddings)
        q_emb = model.encode([query], normalize_embeddings=True)[0]
        s_idx, s_scores = top_k(corpus_emb @ q_emb)

        for system, idxs, scs in [('BM25', b_idx, b_scores), ('semantic', s_idx, s_scores)]:
            for rank, (i, sc) in enumerate(zip(idxs, scs), start=1):
                rows.append({
                    'query_id': qi, 'query': query, 'system': system, 'rank': rank,
                    'paper_id': df.iloc[i]['id'], 'primary_category': df.iloc[i]['primary_category'],
                    'title': df.iloc[i]['title'], 'abstract': df.iloc[i]['abstract'],
                    'score': round(float(sc), 4), 'relevant': '',
                })

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / 'search_eval_top5.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'Wrote {len(rows)} rows ({len(QUERIES)} queries x 2 systems x {TOP_K}) to {out}')
    print('Next: judge each row (relevant = 1 or 0), save as reports/search_eval_top5_judged.csv, then run the score step.')


def run_score(judged_path):
    # Read the judged file (one row per returned paper, with relevant = 1 or 0).
    df = pd.read_csv(judged_path)
    # Stop if any row has not been judged yet, so the score is never partial.
    if df['relevant'].isna().any() or (df['relevant'] == '').any():
        raise SystemExit('Some rows are still unjudged (blank "relevant"). Judge every row before scoring.')
    df['relevant'] = df['relevant'].astype(int)

    # Precision@5 for each query and system: the share of its 5 results that are relevant.
    per_query = (df.groupby(['query_id', 'query', 'system'])['relevant']
                   .mean().unstack('system').reset_index())
    per_query.columns.name = None
    print('Precision@5 per query:')
    print(per_query.to_string(index=False, float_format=lambda x: f'{x:.2f}'))

    means = df.groupby('system')['relevant'].mean()
    print('\nMean precision@5:')
    for system, val in means.items():
        print(f'  {system:10s} {val:.3f}')

    # Paired difference, with a simple standard error across queries
    diff = per_query['semantic'] - per_query['BM25']
    n = len(diff)
    se = diff.std(ddof=1) / math.sqrt(n) if n > 1 else float('nan')
    print(f'\nSemantic minus BM25: {diff.mean():+.3f}  (SE {se:.3f}, n = {n} queries)')
    print(f'Target from Section 1.5: semantic at least 0.10 above BM25 -> '
          f'{"MET" if diff.mean() >= 0.10 else "NOT MET"}')


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)
    p_rank = sub.add_parser('rank')
    p_rank.add_argument('--data', default='data/arxiv_clean.csv')
    p_score = sub.add_parser('score')
    p_score.add_argument('--judged', default='reports/search_eval_top5_judged.csv')
    args = parser.parse_args()

    if args.cmd == 'rank':
        run_rank(args.data)
    else:
        run_score(args.judged)


if __name__ == '__main__':
    main()
