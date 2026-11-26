# Results cache (copied from the Colab notebook and computed from data/arxiv_clean.csv)

Purpose: one place for every number the report uses, so the notebook does not need to be read again.
Sources: `Copy_of_Welcome_To_Colab_final.ipynb` (printed cell outputs) and `data/arxiv_clean.csv` (computed on 2026-11-25).
Use the notebook run for DistilBERT (final run). The first run's numbers are kept below for reference only.

## 1. Data preparation (data_prep.py, notebook cell 5)
- Raw file: arxiv-metadata-oai-snapshot.json, first 400,000 lines scanned (`max_scan` cap).
- Records kept after basic filtering (non-empty title, abstract, category): 400,000.
- Final sample: 29,994 rows, stratified by primary category, `random_state=42`.
- Duplicate abstracts in the final sample: 0. Duplicate IDs: 0. Missing values in any column: 0.

## 2. Variables in data/arxiv_clean.csv
| Column | Meaning |
|---|---|
| id | arXiv identifier |
| title | paper title, LaTeX removed |
| abstract | abstract text, LaTeX removed, whitespace collapsed |
| categories_raw | all arXiv category tags, space-separated (e.g. "cs.CL cs.AI") |
| primary_category | target label: top-level prefix of the first tag, or "other" |
| year | year from `update_date` (the last update, not the original submission year) |

## 3. Class counts (notebook cell 5)
other 8,083; math 6,786; astro-ph 4,897; cond-mat 4,743; cs 2,509; physics 2,131; q-bio 339; stat 306; q-fin 168; eess 32.
Train/test: 23,995 / 5,999 (80/20 stratified, random_state=42).

## 4. EDA numbers (computed)
- Abstract length (words): mean 125.9, std 64.5, median 113, IQR 79 to 163, min 4, max 423.
- Title length (words): mean 9.6, median 9, IQR 7 to 12, min 1, max 42.
- Mean / median abstract words by class: astro-ph 189.7 / 193; q-bio 163.8 / 164; stat 137.2 / 138; cs 141.4 / 135; q-fin 135.2 / 129.5; cond-mat 125.1 / 115; physics 126.2 / 117; other 112.0 / 103; eess 121.4 / 103; math 88.5 / 79.
- Year (update_date): median 2011, IQR 2009 to 2015, min 2007, max 2026.
- Share of papers by year band: 2005 and earlier 0; 2006 to 2010 11,322 (37.7%); 2011 to 2015 16,776 (55.9%); 2016 to 2020 1,317 (4.4%); 2021 to 2026 579 (1.9%).
  Note: the year bands above use pd.cut with right-closed bins (2005, 2010], (2010, 2015], etc. 2007 to 2010 is in the 2006 to 2010 band.
- Peak years: 2015 (6,114), 2009 (4,575), 2012 (3,837). Lowest: 2025 (31), 2022 (40), 2023 (36).
- Categories per paper (number of tags): mean 1.64, median 1, max 9. 44.2% of papers have more than one tag.
- Most common secondary tags in "other": hep-ph 1,897; hep-th 1,455; quant-ph 1,400; gr-qc 880; math-ph 674; nucl-th 537; hep-ex 403; nlin 338.
- eess: all 32 rows are eess.SY (systems and control).
- Spearman correlations (numeric columns):
  | | year | abstract words | title words | abstract chars | tag count |
  |---|---|---|---|---|
  | year | 1.000 | 0.112 | 0.057 | 0.113 | 0.088 |
  | abstract words | 0.112 | 1.000 | 0.208 | 0.991 | 0.004 |
  | title words | 0.057 | 0.208 | 1.000 | 0.207 | -0.042 |
  | abstract chars | 0.113 | 0.991 | 0.207 | 1.000 | 0.014 |
  | tag count | 0.088 | 0.004 | -0.042 | 0.014 | 1.000 |
  Abstract words and abstract characters are almost the same feature (0.991), so only one should be used.
- Abstracts still containing a "$" or a backslash after cleaning: 3,422 (about 11%). These are inline math or LaTeX symbols that the regex did not remove.
- Top distinctive terms per category: `reports/top_terms.csv`.

## 5. Baseline: TF-IDF (20k features, 1-2 grams) + Logistic Regression, balanced weights (notebook cell 9, matches baseline_metrics.json)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| astro-ph | 0.95 | 0.92 | 0.93 | 979 |
| cond-mat | 0.85 | 0.86 | 0.85 | 949 |
| cs | 0.75 | 0.86 | 0.80 | 502 |
| eess | 0.00 | 0.00 | 0.00 | 6 |
| math | 0.89 | 0.86 | 0.88 | 1357 |
| other | 0.92 | 0.78 | 0.85 | 1617 |
| physics | 0.52 | 0.69 | 0.60 | 426 |
| q-bio | 0.50 | 0.75 | 0.60 | 68 |
| q-fin | 0.55 | 0.76 | 0.64 | 34 |
| stat | 0.38 | 0.67 | 0.48 | 61 |
Accuracy 0.8323 (JSON; the handoff had 0.8326). Macro F1 0.6629 (JSON 0.66285; the handoff had 0.6633). Weighted F1 0.8382.

## 6. DistilBERT, FINAL run (notebook cell 12; also in reports/transformer_report.txt)
- Config: distilbert-base-uncased, 10-class head, max length 256, batch 16, lr 2e-5, weight decay 0.01, 3 epochs, eval every epoch, best model by macro F1, early stopping patience 2, Colab T4 GPU.
- Training time: about 19 minutes for 4,500 steps. Training loss averaged 0.3319 over the run.
- Test set (5,999): Accuracy 0.8585, Macro F1 0.6926. Eval loss at epoch 3: 0.4612.
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| astro-ph | 0.95 | 0.95 | 0.95 | 979 |
| cond-mat | 0.87 | 0.87 | 0.87 | 949 |
| cs | 0.83 | 0.87 | 0.85 | 502 |
| eess | 0.00 | 0.00 | 0.00 | 6 |
| math | 0.90 | 0.89 | 0.90 | 1357 |
| other | 0.89 | 0.84 | 0.86 | 1617 |
| physics | 0.60 | 0.65 | 0.62 | 426 |
| q-bio | 0.57 | 0.72 | 0.64 | 68 |
| q-fin | 0.74 | 0.68 | 0.71 | 34 |
| stat | 0.46 | 0.64 | 0.53 | 61 |
Macro avg P 0.68, R 0.71, F1 0.69. Weighted F1 0.86.

## 7. DistilBERT, FIRST run (kept for reference; reports/transformer_metrics.json)
- Test accuracy 0.8581, macro F1 0.6904 (epoch 2 checkpoint).
- Per-epoch validation: epoch 1 loss 0.4833, acc 0.8336, F1 0.6603; epoch 2 loss 0.4197, acc 0.8581, F1 0.6904 (best); epoch 3 loss 0.4520, acc 0.8548, F1 0.6883.
- Training log and curves in reports/transformer_training_log.csv and reports/figures/training_curves.png come from this first run.

## 8. Model comparison (final run vs baseline)
- Accuracy: 0.8323 to 0.8585 (+2.6 points).
- Macro F1: 0.6629 to 0.6926 (+3.0 points).
- Largest gains: physics F1 0.60 to 0.62; stat F1 0.48 to 0.53; cs 0.80 to 0.85; q-fin 0.64 to 0.71; cond-mat 0.85 to 0.87.
- Class "other": F1 0.85 to 0.86; recall rose from 0.78 to 0.84, precision fell from 0.92 to 0.89.
- No class is worse on F1 than the baseline. eess stays at 0.00 for both models.
- eess F1 is 0 for both models (6 test rows, 32 total).

## 9. Semantic search demo (notebook cell 14; also in reports/semantic_search_demo.txt)
Model all-MiniLM-L6-v2. Index: 29,994 abstracts (title + abstract). Query: "graph neural networks for molecules".
Top 5: (1) Complete-Graph Tensor Network States... for Molecules, physics, 0.6112; (2) A self-learning algorithm for biased molecular dynamics, physics, 0.4958; (3) Separation of time-scales and model reduction for stochastic reaction networks, math, 0.4813; (4) On the Mathematical Structure of Balanced Chemical Reaction Networks..., math, 0.4757; (5) A simple model for the evolution of molecular codes..., q-bio, 0.4656.
Observation: no top-5 result is about graph neural networks. Matches come from the word "molecules" and network or graph-like wording.

## 10. Known issues to state in the report
- Sample is the first 400,000 lines of an ID-ordered file, so it skews toward 2007 to 2015.
- `year` is the update year, not the submission year.
- Abstract length and character count are nearly the same feature (r = 0.991).
- eess has 32 rows in total, so it cannot be learned well (F1 0.00 for both models).
- Only the primary (first) category is used as the label. 44% of papers have more than one tag.
- The EDA script failed once in Colab with an IndexError in `top_terms_per_category` (a numpy matrix `.A1` issue). It is fixed in the local `src/eda.py`; the notebook output above is from the old run, and the figures and top_terms.csv came from the local run.
- The DistilBERT training-curve figure is from the first run because the final run's trainer state was not saved locally.
