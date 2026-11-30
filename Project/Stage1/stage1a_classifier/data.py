"""Loading the labeled reports and splitting them into train / validation / test."""
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def load_reports(path=config.CLASSIFIER_DATA) -> pd.DataFrame:
    """Read a CSV with columns `text` and `label` and check the labels are known."""
    df = pd.read_csv(path)
    df["text"] = df["text"].astype(str).str.strip()

    unknown = set(df["label"]) - set(config.LABELS)
    if unknown:
        raise ValueError(f"Unknown labels in {path}: {unknown}. Allowed: {config.LABELS}")
    return df


def split_reports(df: pd.DataFrame):
    """
    Stratified split, so every class keeps the same share in each part.
    Returns (train_df, val_df, test_df).
    """
    train_val, test = train_test_split(
        df,
        test_size=config.TEST_FRACTION,
        stratify=df["label"],
        random_state=config.RANDOM_SEED,
    )
    # VAL_FRACTION is a share of the *whole* dataset, so rescale it.
    val_share = config.VAL_FRACTION / (1 - config.TEST_FRACTION)
    train, val = train_test_split(
        train_val,
        test_size=val_share,
        stratify=train_val["label"],
        random_state=config.RANDOM_SEED,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
