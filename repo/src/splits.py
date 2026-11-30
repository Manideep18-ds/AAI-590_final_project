"""
splits.py
---------
One place that defines the train / validation / test split used by every model.

- Test split: 20% of the papers, stratified by subject group, random_state=42.
  This call is identical to the one used in the earlier runs, so the test papers
  are the same ones reported in the Results.
- Validation split: 10% of the training papers, stratified, random_state=42.
  Used for hyperparameter search, early stopping and checkpoint selection.

Rule: models are tuned on the validation split only. The test split is scored
once per model, after all choices are made.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def make_splits(df: pd.DataFrame, label_col: str = "primary_category"):
    """Return (train_idx, val_idx, test_idx) as arrays of row labels of df."""
    all_idx = df.index.to_numpy()
    y_all = df[label_col].to_numpy()

    train_idx, test_idx = train_test_split(
        all_idx, test_size=0.2, random_state=SEED, stratify=y_all,
    )
    y_train = df.loc[train_idx, label_col].to_numpy()
    train_idx, val_idx = train_test_split(
        train_idx, test_size=0.1, random_state=SEED, stratify=y_train,
    )
    return np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx)


def describe_splits(df: pd.DataFrame, train_idx, val_idx, test_idx) -> dict:
    """Sizes for the report and for a quick sanity check (test should be 5,999)."""
    return {"train": int(len(train_idx)), "validation": int(len(val_idx)), "test": int(len(test_idx))}
