"""Loading reports grouped by bug, and splitting them into train / validation / test."""
import json

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import config
from .text import report_to_text


def load_bug_reports(path=config.EMBEDDER_DATA) -> pd.DataFrame:
    """
    Read a JSONL file with one report per line:
        {"bug_id": "...", "report": "free text", "structured": {Stage 1B JSON}}
    Adds a `text` column: what the embedder actually sees.
    """
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for i, row in enumerate(rows, 1):
        missing = {"bug_id", "report", "structured"} - set(row)
        if missing:
            raise ValueError(f"{path}, line {i}: missing {missing}")
    df = pd.DataFrame(rows)
    df["text"] = df["structured"].apply(report_to_text)
    return df


def split_by_bug(df: pd.DataFrame):
    """
    Split by bug group, so every report of a bug lands in the same part
    (otherwise the test set would contain rewrites of bugs seen in training).
    Returns (train_df, val_df, test_df).
    """
    outer = GroupShuffleSplit(n_splits=1, test_size=config.TEST_FRACTION, random_state=config.RANDOM_SEED)
    train_val_idx, test_idx = next(outer.split(df, groups=df["bug_id"]))
    train_val, test = df.iloc[train_val_idx], df.iloc[test_idx]

    # VAL_FRACTION is a share of the *whole* dataset, so rescale it.
    val_share = config.VAL_FRACTION / (1 - config.TEST_FRACTION)
    inner = GroupShuffleSplit(n_splits=1, test_size=val_share, random_state=config.RANDOM_SEED)
    train_idx, val_idx = next(inner.split(train_val, groups=train_val["bug_id"]))
    train, val = train_val.iloc[train_idx], train_val.iloc[val_idx]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
