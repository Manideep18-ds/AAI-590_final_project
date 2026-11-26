# arXiv Paper Topic Tagging & Semantic Search

This project is part of the AAI-590 course in the Applied Artificial Intelligence Program at the University of San Diego (USD).

**Project Status:** Active (Week 5 of 7). Training and baseline results are complete. Semantic search and the written report are in progress.

**Start here:** [`HANDOFF.md`](HANDOFF.md) has the full project context, current blockers, and next steps.

## Project Intro/Objective

Researchers and students searching arXiv often struggle to find relevant papers using keyword search alone, and new papers are not always tagged with every topic they touch. The main purpose of this project is to automatically tag scientific paper abstracts with their primary research topic and let users search papers by meaning rather than exact keyword match. This is useful for literature review, research discovery, and automatically organizing large paper collections where manual tagging doesn't scale.

## Partner(s)/Contributor(s)

- Manideep Reddy Geetla
- Laxminag [Last Name]

## Methods Used

- Natural Language Processing (NLP)
- Machine Learning (TF-IDF + Logistic Regression baseline)
- Deep Learning (fine-tuned Transformer: DistilBERT)
- Sentence embeddings / semantic search
- Data Visualization

## Technologies

- Python
- scikit-learn
- PyTorch / HuggingFace Transformers
- sentence-transformers
- pandas, matplotlib, seaborn

## Project Description

**Dataset:** arXiv metadata snapshot, hosted on Kaggle by Cornell University (`Cornell-University/arxiv`), released under a CC0 public domain license. The full snapshot contains metadata (title, abstract, category, authors, dates) for over 1.7 million papers. For this project, we stream-read the first 400,000 records of the raw JSON-lines file and keep a stratified sample of 29,994 cleaned records. These cover 10 primary category groups (cs, math, physics, astro-ph, cond-mat, eess, stat, q-bio, q-fin, econ) plus "other." Because the file is ordered by paper ID, the sample is skewed toward older papers; this is a limitation.

**Approach:**
1. **Data cleaning** (`src/data_prep.py`): strip LaTeX and whitespace noise from abstracts, drop duplicate abstracts, collapse multi-category tags to a single primary top-level category, and take a stratified subsample.
2. **EDA** (`src/eda.py`): category distribution, abstract length distribution, papers-per-year trend, and top distinctive terms per category.
3. **Baseline model** (`src/train_baseline.py`): TF-IDF + Logistic Regression, a traditional ML approach for comparison.
4. **Deep learning model** (`src/train_transformer.py`): fine-tunes a pretrained DistilBERT transformer for 10-class topic classification, then evaluates it on the held-out test split. This is the required neural network component, built via the fine-tuning route permitted by the course guidelines.
5. **Figures** (`src/plot_results.py`): training curves and a baseline-versus-DistilBERT comparison, built from saved outputs.
6. **Semantic search demo** (`src/semantic_search.py`): uses a pretrained sentence-transformer to embed abstracts and retrieve papers by meaning-based similarity to a free-text query.

**Research questions explored:** How well can a pretrained transformer, fine-tuned on a modest sample, classify papers into broad topic areas compared to a classical TF-IDF baseline? Does semantic search surface more relevant results than keyword overlap alone?

**Results (held-out test set, n = 5,999):**

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.8326 | 0.6633 |
| DistilBERT, fine-tuned (best checkpoint, epoch 2) | 0.8581 | 0.6904 |

DistilBERT validation accuracy and macro F1 peaked at epoch 2 and dipped slightly at epoch 3, while validation loss rose after epoch 2. This suggests mild overfitting, which the early-stopping callback and best-checkpoint selection address. Rare categories (eess with 32 papers, stat, q-fin) score poorly for both models, which drags macro F1 down. Per-class DistilBERT scores are not yet available; see `HANDOFF.md`.

**Roadblocks/challenges:** Multi-category papers (a paper can belong to several arXiv categories) required collapsing to a single primary label to keep the classification task tractable within the course timeline. This is a simplification and a direction for future multi-label work. Colab GPU availability and session disconnects interrupted training, which we handled with per-epoch checkpoints and a single resumable training script.

## Installation

1. Clone this repository.
2. Open the project in Google Colab (recommended, with a T4 GPU for DistilBERT), or install locally:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the pipeline in order:
   ```bash
   python src/data_prep.py --n-samples 30000 --out data/arxiv_clean.csv --raw-jsonl path/to/arxiv-metadata-oai-snapshot.json
   python src/eda.py --data data/arxiv_clean.csv --fig-dir reports/figures
   python src/train_baseline.py --data data/arxiv_clean.csv
   python src/train_transformer.py --data data/arxiv_clean.csv --epochs 3   # GPU recommended
   python src/plot_results.py
   python src/semantic_search.py --data data/arxiv_clean.csv --query "graph neural networks for molecules"
   ```
   The raw JSON file comes from Kaggle (`Cornell-University/arxiv`). It is not committed to this repo.

   `train_transformer.py` is safe to re-run after an interruption. It resumes from the newest checkpoint that contains model weights, or skips training if a finished model exists. It then evaluates on the test split.

## Repository Structure

```
repo/
├── README.md                  # this file (project description and results)
├── HANDOFF.md                 # full project context, status, and next steps
├── requirements.txt           # Python dependencies
├── data/                      # cleaned CSV output (raw data not committed)
├── src/
│   ├── data_prep.py           # DATA CLEANING: raw JSON -> cleaned, stratified sample
│   ├── eda.py                 # EXPLORATORY DATA ANALYSIS: plots and top terms
│   ├── train_baseline.py      # MODEL DESIGN + TRAINING: TF-IDF + Logistic Regression
│   ├── train_transformer.py   # MODEL DESIGN + TRAINING + OPTIMIZATION + EVALUATION: DistilBERT
│   ├── plot_results.py        # RESULTS: training curves and model comparison figures
│   └── semantic_search.py     # MODEL/PIPELINE ANALYSIS: semantic retrieval demo
├── notebooks/
│   └── capstone_pipeline.ipynb  # older Colab notebook (superseded by the scripts above)
└── reports/
    ├── figures/                       # EDA and results plots
    ├── top_terms.csv                  # most distinctive terms per category
    ├── baseline_metrics.json          # baseline test-set metrics and per-class report
    ├── transformer_metrics.json       # DistilBERT test-set metrics
    ├── transformer_trainer_state.json # DistilBERT training log (per-step and per-epoch)
    └── transformer_training_log.csv   # the same log as a table, for plotting
```

## License

MIT License (code). Dataset is CC0 (public domain), per Kaggle's arXiv metadata listing. Verify current license terms on the dataset page before final submission.

## Acknowledgments

Thanks to our course instructor for feedback throughout the capstone, and to Cornell University / Kaggle for hosting the arXiv metadata dataset.
