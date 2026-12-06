# Setup and run guide

This guide explains how to install the project, prepare the data and run each step. The project was run in Google Colab with a T4 GPU. The steps also work on a local machine, with the CPU timings noted below.

## 1. Requirements

- Python 3.10 or later (the Colab runs used Python 3.13).
- A Google account for Colab and Google Drive (recommended), or a local machine with at least 8 GB of RAM.
- A Kaggle account to download the arXiv metadata snapshot.
- A GPU is needed only for the BiLSTM and DistilBERT training and for the semantic-search encoding. Everything else runs on the CPU.

## 2. Install the packages

```bash
pip install -r requirements.txt
```

In Colab, run the same command in a cell, after `%cd` to the repository folder.

## 3. Get the data

1. Download the arXiv metadata snapshot from Kaggle: `Cornell-University/arxiv`. The file is `arxiv-metadata-oai-snapshot.json` (about 1.2 GB).
2. Put the file on your machine, or in your Google Drive folder next to the repository.
3. Run the cleaning script. It reads the first 400,000 records and writes `data/arxiv_clean.csv`:

```bash
python src/data_prep.py --n-samples 30000 --out data/arxiv_clean.csv --raw-jsonl path/to/arxiv-metadata-oai-snapshot.json
```

The output has 29,994 rows. If the file is already in `data/`, skip this step.

## 4. Google Drive layout (Colab)

Keep the repository in Drive so that the results are saved between sessions:

```
MyDrive/
└── repo/
    ├── data/arxiv_clean.csv
    ├── src/
    ├── reports/
    └── notebooks/
```

Colab commands, run in this order at the top of a notebook:

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/repo
!pip install -q -r requirements.txt
```

## 5. Run order

| Step | Command | Where | Time (approximate) |
|---|---|---|---|
| Clean the data | `python src/data_prep.py …` | CPU | minutes (depends on the raw file) |
| EDA | `python src/eda.py --data data/arxiv_clean.csv --fig-dir reports/figures` | CPU | a few minutes |
| TF-IDF baseline | `python src/train_baseline.py --data data/arxiv_clean.csv` | CPU | 20–40 minutes |
| BiLSTM from scratch | `python src/train_scratch.py --data data/arxiv_clean.csv --tag scratch --save-model` | GPU recommended | 20–40 minutes |
| DistilBERT (one run per learning rate) | `python src/train_transformer.py --data data/arxiv_clean.csv --lr 3e-5 --out-dir reports/transformer_lr3e-5 --tag lr3e-5` | T4 GPU | about 20–27 minutes per run |
| Semantic search demo | `python src/semantic_search.py --data data/arxiv_clean.csv --query "graph neural networks for molecules"` | GPU recommended | about 1 minute on a T4 |
| Search evaluation | `python src/search_eval.py rank --data data/arxiv_clean.csv`, then `score` on the judged file | GPU recommended | about 2 minutes on a T4 (rank) |
| Report figures | `python src/make_report_figures.py` (from the repository root) | CPU | seconds |

The DistilBERT runs resume from the last checkpoint if the session disconnects, and a finished run is not retrained. Run `train_transformer.py` once for each of `1e-5`, `2e-5` and `3e-5`, each with its own `--out-dir` and `--tag`.

## 6. Notebooks

`notebooks/final_project_run.ipynb` runs the same steps with saved outputs. Its training cells are reference only; the results are read from `reports/`.

## 7. Search evaluation (manual step)

`search_eval.py rank` writes `reports/search_eval_top5.csv`. Each row has an empty `relevant` column. A person reads each returned abstract and enters 1 (relevant) or 0 (not relevant). The judged file is saved as `reports/search_eval_top5_judged.csv`, and `search_eval.py score` reads it. The score step stops if any row is still unjudged.

## 8. Troubleshooting

- **`FileNotFoundError: data/arxiv_clean.csv`**: run the cleaning step, or copy the file into `data/`.
- **`GPU available: False`**: change the runtime to T4 GPU (Runtime > Change runtime type), then rerun the setup cell.
- **Session disconnected during training**: rerun the same command. The script resumes from the last checkpoint.
- **`python3: can't open file .../src/…`**: the working folder is wrong. Run `%cd` to the repository folder first, and check that the script is in `src/`.
- **Hugging Face warning about unauthenticated requests**: harmless. It only means downloads may be slower.
