# HANDOFF: arXiv Topic Tagging & Semantic Search (AAI-590 Capstone)

Read this file first. It holds the full project context, current state, known problems, and next steps. The README (`repo/README.md`) holds the public project description.

Last updated: 2026-11-25, Week 5 of 7 (about one week left).

---

## 1. Project summary

Team of 2: Manideep (Manideep Reddy Geetla) and Laxminag (last name unknown; README has a placeholder).

The project classifies arXiv paper abstracts by primary subject category and lets users search papers by meaning.

- **Data:** Kaggle dataset `Cornell-University/arxiv` (arXiv metadata snapshot, about 1.7M records, CC0 license). We use a 30k sample.
- **Models:**
  - Baseline: TF-IDF + Logistic Regression (traditional ML).
  - Deep learning: `distilbert-base-uncased` fine-tuned for classification (satisfies the course's neural-network requirement).
  - Semantic search: `all-MiniLM-L6-v2` sentence embeddings with cosine similarity.
- **Course requirement:** a deep learning model that is trained (fine-tuning counts), plus enough complexity for a capstone. Our complexity comes from comparing two models and building a classify-plus-retrieve pipeline.

Why this project was chosen: the user asked for a non-basic, AI-based project and wanted to avoid fraud, forecasting, and churn. The team considered and rejected the churn (Olist) option because of the extra build time with one week left.

## 2. Course rules

Source: `AAI-590 Capstone Project Guidelines (1).pdf`.

- Team of 2, 15 hrs/person/week, 7 weeks.
- At least one neural network or deep learning model. Traditional ML may also be used.
- Model training is required. Fine-tuning a pretrained model counts.
- Original work. Following a tutorial is not allowed.
- Report: 15-page limit for a team of 2, APA citations, formal style for semi-technical stakeholders.
- GitHub repo: a README describing every file, code comments, and clearly labeled sections for data cleaning, EDA, model design, training, optimization, and analysis.
- Presentation: 5–10 minute video, at least 5 visualizations, each person speaks at least 2 minutes.

## 3. Weekly deliverables and status

| Week | Deliverable | Status |
|---|---|---|
| 1 | Introduction draft: problem, why, end user, data source, goal/hypothesis | Answers exist in chat only. **No report file yet.** |
| 2 | Project management plan (CRISP-DM, Gantt, or Kanban) with dates, owners, and reviewers | **Not started.** The user said they'd handle project-management tools. Skip the PM PDF unless asked. |
| 3 | Data cleaning, EDA, Data Summary draft | Code done and run. **Summary not written.** |
| 4 | Literature Review draft and methods/tools chosen | **Not started.** |
| 5 | Model training, Methodology draft | Training done for both models. **Methodology draft not written.** |
| 6 | Training/optimization complete, Results draft | Results numbers available (Section 6). **Results draft not written.** |
| 7 | Presentation video, GitHub repo, final report, peer evaluation | Not started. |

The team plans to submit Week 1–4 drafts together with a note to the professor about the late consolidation, then do Weeks 5–6 once results exist. Confirm with the user before changing this.

**Work split:** alternate roles each week between Manideep and Laxminag, covering both code and writing. Decide each week's split with the user before assigning anything.

## 4. Data facts (from the actual run)

- Raw file: `arxiv-metadata-oai-snapshot.json` (about 1.2 GB), uploaded to Google Drive.
- `data_prep.py` scanned the first 400,000 lines and kept 400,000 usable records. Its `max_scan` limit caps the scan, and the file is ordered by ID, so the sample is skewed toward older papers. **Document this as a limitation** in the Data Summary.
- Final sample: 29,994 rows (stratified to about 30k), with 23,995 training and 5,999 test rows (80/20 split, `random_state=42`).
- Class counts: other 8,083; math 6,786; astro-ph 4,897; cond-mat 4,743; cs 2,509; physics 2,131; q-bio 339; stat 306; q-fin 168; eess 32.
- Abstract length: mean 126 words, median 113, range 4–423.
- Rare classes are a problem. `eess` has only 32 rows, which drags down macro F1 for both models.

## 5. Code files (local source of truth: `repo/`)

Drive copy (what Colab runs): `/content/drive/MyDrive/repo`. **The two copies can drift.** After any local change, re-upload the changed file to Drive.

| File | Purpose | Status |
|---|---|---|
| `src/data_prep.py` | Clean raw JSON-lines, collapse to primary category, stratified sample to `data/arxiv_clean.csv` | Ran successfully |
| `src/eda.py` | Category, length, and per-year plots; top terms to `reports/top_terms.csv` | Ran successfully. The `.A1` bug is fixed locally, but the Drive copy may still have it. |
| `src/train_baseline.py` | TF-IDF (20k features, 1–2 grams) + Logistic Regression, balanced class weights | Ran successfully |
| `src/train_transformer.py` | **Single file** for DistilBERT: train, resume from valid checkpoint, evaluate on test set, write per-run metrics and classification report | Current version needs re-upload to Drive. Not yet run in its new form. |
| `src/plot_results.py` | Builds `training_curves.png` and `model_comparison.png` from saved reports | Ran successfully locally |
| `src/semantic_search.py` | MiniLM embeddings over title + abstract; top-k cosine search for a query | **Not run yet.** Needs `data/arxiv_clean.csv` locally or on Drive. |
| `notebooks/capstone_pipeline.ipynb` | Old Colab notebook that uses `git clone` | **Superseded.** Do not use until updated. |
| `requirements.txt` | Pins `transformers>=4.46` and other packages | Current |
| `README.md` | Project README | Results section and file list updated to match this handoff |
| `HANDOFF.md` | This file | Current |

Removed: `src/evaluate_transformer.py` (merged into `train_transformer.py`).

Known fixes already applied locally:
- `Trainer(tokenizer=...)` changed to `Trainer(processing_class=...)` for newer `transformers`.
- Fixed `.A1` in `eda.py`.
- Checkpoints are saved to `reports/transformer_model/` after each epoch, with `save_total_limit=2`.

Expected warnings at DistilBERT load time (harmless): `vocab_*` UNEXPECTED keys and `classifier` / `pre_classifier` MISSING keys. The classification head is newly initialized for our 10 classes.

## 6. Results so far (test set, n = 5,999)

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.8326 | 0.6633 |
| DistilBERT, best checkpoint (epoch 2) | 0.8581 | 0.6904 |

DistilBERT per epoch (validation, same test split):

| Epoch | Eval loss | Accuracy | Macro F1 |
|---|---|---|---|
| 1 | 0.4833 | 0.8336 | 0.6603 |
| 2 (best) | 0.4197 | 0.8581 | 0.6904 |
| 3 | 0.4520 | 0.8548 | 0.6883 |

Notes for the write-up:
- Training loss fell from about 0.5 to about 0.26–0.30 by epoch 2.9, while validation loss rose after epoch 2. That's a mild sign of overfitting, and the early-stopping callback and the epoch-2 choice are the response. Describe the curve in the Results section.
- `reports/transformer_metrics.json` says `"epoch": 3.0`, but its metrics come from the best checkpoint (epoch 2). Explain this in the write-up.
- Per-class DistilBERT scores were never saved. The baseline has them in `reports/baseline_metrics.json`.

Source files for these numbers: `repo/reports/baseline_metrics.json`, `repo/reports/transformer_metrics.json`, `repo/reports/transformer_trainer_state.json`, and `repo/reports/transformer_training_log.csv`.

Figures: `repo/reports/figures/training_curves.png`, `model_comparison.png`, `category_distribution.png`, `abstract_length_hist.png`, `papers_per_year.png`.

## 7. Model weights and the open decision

- The first run produced checkpoints `checkpoint-1500`, `checkpoint-3000`, and `checkpoint-4500`, but only `checkpoint-1500` has `model.safetensors` in the copy the user downloaded. The top-level model folder has no weights either.
- Check the Drive folder `reports/transformer_model/` before assuming the weights are lost. The Drive sync may have been incomplete.
- Consequence: the current script will resume from `checkpoint-1500`, redo epochs 2–3 (about 3,000 steps, roughly 18–20 min on a T4 GPU), then evaluate and write `transformer_report.txt` with per-class scores.
- **Decision pending:** do you need per-class DistilBERT scores for the Results section? If not, skip the rerun. The numbers in Section 6 are enough.
- A rerun will overwrite Drive's `transformer_metrics.json`. The copies in `repo/reports/` are safe. Expect results to differ slightly from the first run.

## 8. Current blocker

**Runtime is on CPU.** Colab reported `GPU: False`. Do not start training on CPU. It would take hours.

Fix:
1. Runtime → Change runtime type → T4 GPU → Save.
2. Rerun the mount cell, then `%cd /content/drive/MyDrive/repo` and `!pip install -q -r requirements.txt`.
3. Check `import torch; print(torch.cuda.is_available())`. It should print `True`. If not, wait a few minutes or try Disconnect and delete runtime, then reconnect.

Also: before training, make sure the new `src/train_transformer.py` is uploaded to Drive. The old Drive copy has the old logic.

## 9. How to run (Colab, Drive copy)

Repo path in Drive: `/content/drive/MyDrive/repo`. Raw data path: `/content/drive/MyDrive/arxiv-metadata-oai-snapshot.json`. Confirm this is correct, since the file may be inside `repo/` instead.

1. Mount Drive: `from google.colab import drive; drive.mount('/content/drive')`
2. `%cd /content/drive/MyDrive/repo` then `!pip install -q -r requirements.txt`
3. Data prep: `!python src/data_prep.py --n-samples 30000 --out data/arxiv_clean.csv --raw-jsonl "/content/drive/MyDrive/arxiv-metadata-oai-snapshot.json"`
4. EDA: `!python src/eda.py --data data/arxiv_clean.csv --fig-dir reports/figures`
5. Baseline: `!python src/train_baseline.py --data data/arxiv_clean.csv`
6. DistilBERT (GPU): `!python src/train_transformer.py --data data/arxiv_clean.csv --epochs 3`
   - Skips training if a finished model exists. Otherwise resumes from the newest checkpoint with weights. Then evaluates on the test split.
   - Writes `reports/transformer_metrics.json` and `reports/transformer_report.txt`.
   - Raises an error rather than retraining from scratch if checkpoints exist without weights.
7. Figures: `!python src/plot_results.py`
8. Semantic search: `!python src/semantic_search.py --data data/arxiv_clean.csv --query "graph neural networks for molecules"`

Local runs: the repo's `data/` folder is empty on the local machine. To run semantic search locally, copy `data/arxiv_clean.csv` from Drive into `repo/data/`, or run step 8 in Colab.

## 10. Next steps (in order)

1. Switch Colab to GPU and confirm `True`.
2. Decide whether to rerun DistilBERT for per-class scores (Section 7). If yes, run step 6 and paste the output.
3. Run semantic search (step 8) and paste the top-5 output. Use this as a qualitative demo for the Results section.
4. Write the Introduction draft into the template (`AAI590 Capstone Project Template (1).docx`). Use the Week 1 answers from the chat. Keep it to 1–2 pages, formal prose, not a Q&A.
5. Write the Data Summary: variables in plain language, cleaning steps, the sampling limitation, EDA findings, and correlations (compute these before writing).
6. Write the Literature Review with verified citations. Required at minimum:
   - arXiv dataset (Cornell University, via Kaggle)
   - DistilBERT: Sanh et al. (2019)
   - BERT: Devlin et al. (2019), already in the template
   - Transformer: Vaswani et al. (2017), already in the template
   - Sentence-BERT: Reimers & Gurevych (2019)
   - SciBERT: Beltagy et al. (2019)
   - TF-IDF / Logistic Regression as needed
   Verify every citation. Do not invent references.
7. Write the Methodology: DistilBERT (10-class head), 80/20 stratified split, 3 epochs, batch 16, lr 2e-5, weight decay 0.01, early stopping on macro F1, baseline details.
8. Write Results from Section 6 and the figures. Then Conclusion.
9. Week 7: presentation (5–10 min, at least 5 visualizations), GitHub repo, final report (15 pages max), peer evaluation.

## 11. Ground rules for any agent continuing this

- Ask before picking the work split, changing project scope, or making submission decisions.
- Never invent Laxminag's last name, emails, citations, or results. Mark missing numbers as pending.
- Do not commit or push unless the user asks. If you do commit, follow the attribution rule in the session instructions.
- Keep README and code comments in sync with the code. The rubric grades documentation.
- The user is short on time. Prefer something that runs over extra features.
- Don't store personal details (emails, contact info) in files or requests to external services.

## 12. File paths to read

Project:
- This handoff: `C:\Users\ManideepReddyGeetla\Downloads\final_project\repo\HANDOFF.md`
- README: `C:\Users\ManideepReddyGeetla\Downloads\final_project\repo\README.md`
- Source: `C:\Users\ManideepReddyGeetla\Downloads\final_project\repo\src\`
- Results: `C:\Users\ManideepReddyGeetla\Downloads\final_project\repo\reports\`
- Requirements: `C:\Users\ManideepReddyGeetla\Downloads\final_project\repo\requirements.txt`

Course materials (in `C:\Users\ManideepReddyGeetla\Downloads\final_project\`):
- Guidelines: `AAI-590 Capstone Project Guidelines (1).pdf`
- Report template: `AAI590 Capstone Project Template (1).docx`
- Weekly rubric and requirements: `assignment_requirement.txt`
- GitHub README guide: `Instruction-README_GitHub-AAI (12).docx`
- Project-management PDF: `What Project Management Tools to Use for Data Science Projects _ by Andrew Stepanov _ Towards Data Science.pdf` (not needed now)

Previous results (original Drive download, for reference only):
- `C:\Users\ManideepReddyGeetla\Downloads\reports-20261125T151206Z-1-001\reports\`
