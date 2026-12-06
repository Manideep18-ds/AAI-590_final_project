# arXiv Paper Topic Tagging and Semantic Search

This project is part of the AAI-590 course in the Applied Artificial Intelligence Program at the University of San Diego (USD).

**Project Status:** Completed (code and results final; report and presentation due 7 December 2026)

**Team:** Manideep Reddy Geetla (mreddy@sandiego.edu) and Laxminag Mamillapalli (lmamillapalli@sandiego.edu)

**Setup instructions:** see [docs/SETUP.md](docs/SETUP.md) for installation, data preparation and how to run each step.

## Installation

The full run uses Google Colab with a T4 GPU. Install the packages with:

```bash
pip install -r requirements.txt
```

Follow [docs/SETUP.md](docs/SETUP.md) for the data download, the Google Drive folder layout and the run order.

## Project Intro/Objective

Researchers and students searching arXiv often struggle to find relevant papers with keyword search alone, and many papers are not tagged with every topic they cover. This project tags each paper abstract with its primary subject group and lets users search papers by meaning rather than exact keywords.

The project compares a classical TF-IDF and logistic regression baseline with a fine-tuned DistilBERT transformer for subject classification, and compares BM25 keyword search with semantic search (sentence embeddings) for retrieval. The end user is a researcher or student doing a literature review, and the result is one pipeline that tags a new abstract and returns the closest papers to a query.

## Methods Used

- Natural Language Processing (NLP)
- Machine Learning (TF-IDF with logistic regression)
- Deep Learning (a bidirectional LSTM built from scratch; DistilBERT fine-tuned from pretrained weights)
- Sentence embeddings and semantic search
- Data Visualization and Exploratory Data Analysis (EDA)
- Statistical testing (Kruskal–Wallis test)

## Technologies

- Python
- pandas, NumPy, SciPy
- scikit-learn
- PyTorch and Hugging Face Transformers
- sentence-transformers
- matplotlib, seaborn
- Google Colab (T4 GPU)

## Project Description

**Partners:** Manideep Reddy Geetla and Laxminag Mamillapalli.

**Dataset:** the arXiv metadata snapshot (`Cornell-University/arxiv` on Kaggle, CC0 licence). The raw file is a JSON-lines file of about 1.7 million records. We read its first 400,000 records and keep a stratified sample of **29,994 papers** after cleaning. The cleaned file has 6 columns:

| Column | Meaning |
|---|---|
| `id` | arXiv identifier |
| `title` | paper title (LaTeX removed) |
| `abstract` | abstract text (LaTeX and extra whitespace removed) |
| `categories_raw` | all arXiv category tags on the paper |
| `primary_category` | label: the top-level group of the first tag (nine named groups plus "other") |
| `year` | year of the last update |

The label groups are cs, math, physics, astro-ph, cond-mat, eess, stat, q-bio, q-fin and other. The sample is skewed toward 2007–2015 because the source file is ordered by identifier.

**Questions and hypotheses:**

1. Can a fine-tuned pretrained transformer classify papers into subject groups more accurately than a TF-IDF and logistic regression baseline? Hypothesis: yes, on macro F1.
2. Does a bidirectional LSTM trained from random weights reach a useful score, to show what a model built from scratch can do on the task?
3. Does meaning-based search return more relevant papers than BM25 keyword search? Hypothesis: yes, on precision@5 by at least 0.10.

**Analysis and modelling:** exploratory analysis of group sizes, abstract lengths and distinctive terms per group; a validation-based search over the hyperparameters of each model; test-set evaluation once per model; per-group F1 analysis; and a precision@5 comparison of the two search methods on 15 judged queries.

**Results (test set, n = 5,999; settings chosen on validation, n = 2,400):**

| Model | Setting chosen on validation | Validation macro F1 | Test macro F1 | Test accuracy |
|---|---|---|---|---|
| TF-IDF + logistic regression (tuned) | C = 4, 50k features, 1–2 grams | 0.7348 | 0.6745 | 0.84 |
| BiLSTM built from scratch | hidden 256, dropout 0.3, learning rate 3e-3 | 0.6805 | 0.6577 | 0.8300 |
| DistilBERT, fine-tuned (learning rate 3e-5, main model) | best epoch 3 | 0.7068 | 0.6870 | 0.8528 |

DistilBERT at learning rates 1e-5 and 2e-5 scored test macro F1 0.6839 and 0.6906. The learning rate made little difference in this range. The baseline has the highest validation score, but DistilBERT has the higher test score; the report discusses this.

**Search results (15 judged queries, precision@5):** BM25 0.640, semantic 0.747, difference +0.107 (standard error 0.061).

**Roadblocks and challenges:**
- Multi-category papers: a paper can belong to several arXiv categories. We kept one primary label to keep the task manageable. Multi-label tagging is future work.
- Colab GPU availability and session disconnects. Each DistilBERT run saves a checkpoint every epoch and resumes from it, and a finished run is not retrained.
- Rare groups (eess, stat, q-fin) score poorly for every model, which lowers macro F1.
- Model selection: several selected settings are at the edge of their search grid (for example C = 4 and learning rate 3e-5), so a wider search could find better values.

## Project element map

The course requires these elements to be clearly labelled. The table shows where each one is in the repository.

| Project element | Where it is |
|---|---|
| Data cleaning | `src/data_prep.py` |
| Exploratory data analysis | `src/eda.py` (and Section 4 of `notebooks/final_project_run.ipynb`) |
| Model / pipeline design and building | `src/splits.py`, `src/train_baseline.py`, `src/train_scratch.py`, `src/train_transformer.py` |
| Model training | the same three training scripts |
| Model optimization | validation search inside each training script (grids and early stopping) |
| Model / pipeline analysis and discussion | `notebooks/final_project_run.ipynb`, `src/semantic_search.py`, `src/search_eval.py`, `src/make_report_figures.py` |

## Files

### Data preparation and exploration
| File | What it does |
|---|---|
| `src/data_prep.py` | Reads the raw arXiv JSON-lines file, keeps the first 400,000 records with a title, abstract and category, removes LaTeX and duplicate abstracts, labels each paper with its primary group (or "other"), and draws a stratified sample of 29,994 papers to `data/arxiv_clean.csv`. |
| `src/eda.py` | Exploratory analysis. Saves the category, abstract-length and papers-per-year figures; the abstract-length-by-group box plot with the Kruskal–Wallis test; the most frequent terms per group (`reports/top_terms.csv`); and the distinctive terms per group by smoothed log-odds (`reports/distinctive_terms_logodds.csv`). |

### Splitting and models
| File | What it does |
|---|---|
| `src/splits.py` | Defines the single split used by every model: 20% test (seed 42), then 10% of the remaining papers as validation. All choices use validation; the test set is scored once. |
| `src/train_baseline.py` | TF-IDF and logistic regression. Searches 12 settings on validation, refits the best on the training set, and scores the test set once. Writes `reports/baseline_tuned_metrics.json` and `reports/baseline_tuned_model.joblib`. |
| `src/train_scratch.py` | Bidirectional LSTM built from random weights (no pretrained component). Searches 8 settings on validation with early stopping, and scores the selected setting on the test set. Writes `reports/scratch_metrics_scratch.json` and `reports/scratch_report_scratch.txt`. Use `--save-model` to save the weights. |
| `src/train_transformer.py` | Fine-tunes pretrained `distilbert-base-uncased` on the training set, selects checkpoints on validation macro F1 (early stopping, patience 2), and scores the test set once. Run once per learning rate with `--lr`, `--out-dir` and `--tag`. Writes `reports/transformer_metrics_<tag>.json` and `reports/transformer_report_<tag>.txt`. |
| `src/semantic_search.py` | Meaning-based search. Encodes each title and abstract with `all-MiniLM-L6-v2` and returns the five papers with the highest cosine similarity to a query. |
| `src/search_eval.py` | Search evaluation. `rank` runs BM25 and semantic search for 15 queries and writes the top five results per query to `reports/search_eval_top5.csv`. `score` reads the judged file and reports precision@5 per query, the means and the paired difference. |
| `src/plot_results.py` | Earlier helper for training-curve and comparison figures. **Not used for the report, and it does not run on the current output files** (it reads older JSON keys). Kept for reference; see Limitations. |

### Report figures
| File | What it does |
|---|---|
| `src/make_report_figures.py` | Draws the report's diagrams (Figures 4.1–4.3) and result charts (Figures 5.1–5.2) from the reported numbers. Run from the repository root. Output: `reports/figures/report/`. |

### Notebooks
| File | What it is |
|---|---|
| `notebooks/final_project_run.ipynb` | Complete Colab run with saved outputs: setup, data check, baseline, BiLSTM, all three DistilBERT learning rates, search demo and evaluation, and figures. This is the run behind the results above. |
| `notebooks/final_project_run_1.ipynb` | Earlier Colab run (DistilBERT and BiLSTM outputs only). Kept for reference. |
| `notebooks/capstone_pipeline.ipynb` | Earlier Colab notebook, superseded by the scripts above. Kept for reference. |

### Reports (outputs)
| File | What it is |
|---|---|
| `reports/baseline_tuned_metrics.json` | Baseline search results, validation and test scores, and the per-group report. |
| `reports/baseline_metrics.json` | Earlier untuned baseline run (kept for the record; not the reported model). |
| `reports/scratch_metrics_scratch.json`, `reports/scratch_report_scratch.txt` | BiLSTM search results, test scores and per-group report. |
| `reports/transformer_metrics_lr1e-5.json`, `…lr2e-5.json`, `…lr3e-5.json` | DistilBERT test scores and per-group reports for each learning rate. |
| `reports/transformer_training_log.csv`, `reports/transformer_trainer_state.json` | Training logs from the first DistilBERT run. |
| `reports/search_eval_top5_judged.csv` | The 150 judged search results (top five for each of 15 queries, by two methods). |
| `reports/search_eval_top5.csv` | The same results before judging (written by `search_eval.py rank`). |
| `reports/top_terms.csv` | Most frequent terms per group (after stop-word removal). |
| `reports/distinctive_terms_logodds.csv` | Most distinctive terms per group (smoothed log-odds). |
| `reports/semantic_search_demo.txt` | Top five results for the demonstration query. |
| `reports/results_cache.md` | Numbers copied from the Colab runs, for checking. |
| `reports/figures/` | Exploratory and results figures. |
| `reports/figures/report/` | Figures used in the report (4.1–4.3 and 5.1–5.2). |

Large files (trained model weights, the fitted baseline and the raw data) are not committed; see `.gitignore`. They can be regenerated with the scripts above.

## Data

The source is the arXiv metadata snapshot (`Cornell-University/arxiv`) on Kaggle, released under CC0. The raw file is about 1.2 GB and is not committed. Download it, place it on your machine or in Google Drive, then run `src/data_prep.py`. It writes `data/arxiv_clean.csv` (29,994 rows). See [docs/SETUP.md](docs/SETUP.md).

## Limitations

- The sample comes from the first 400,000 records, which are ordered by identifier. It skews toward papers from 2007 to 2015, so results may not transfer to recent papers.
- Only the primary category is used as the label. Multi-label tagging is future work.
- The `eess` group has 32 papers and 6 test papers, so its scores are not reliable.
- Each model was trained once per setting. Run-to-run variation was not measured.
- The search evaluation uses 15 queries and one set of judgments. A larger study would need more queries and independent judges.
- Several selected settings are at the edge of their search grid, so a wider search may find better values.
- `src/plot_results.py` does not run on the current output files and is not used for the report.

## License

Code: MIT License (see [LICENSE](LICENSE)). Data: CC0 (public domain), per the Kaggle dataset page.

## Acknowledgments

Thanks to our course instructor for feedback throughout the capstone, and to Cornell University and Kaggle for hosting the arXiv metadata dataset.
