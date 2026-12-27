"""
Loading the severity training data from the data folder, and splitting it.

Every .csv in config.TRAINING_DATA_DIR (or the file / folder given with --data) is read.
A file needs:
  - a text column, named `text`, or `summary` and / or `description` (Bugzilla), joined
  - a severity column, named `severity` (or `label`), with either our levels
    (low, medium, high, very_high / "very high") or Bugzilla's
    (blocker, critical, major, normal, minor, trivial)
Rows with other labels (e.g. "enhancement") or empty text are skipped, and the
loader says how many.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import config

TEXT_COLUMNS = ["text", "summary", "description", "short_desc"]
LABEL_COLUMNS = ["severity", "label", "bug_severity"]


def normalize_label(value):
    """'Very High' -> 'very_high', 'critical' -> 'very_high', 'enhancement' -> None."""
    label = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if label in config.LEVELS:
        return label
    return config.BUGZILLA_MAPPING.get(label)


def _read_one(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    text_cols = [c for c in TEXT_COLUMNS if c in df.columns]
    label_col = next((c for c in LABEL_COLUMNS if c in df.columns), None)
    if not text_cols or label_col is None:
        raise ValueError(f"{path.name}: needs a text column ({' / '.join(TEXT_COLUMNS)}) and a severity "
                         f"column ({' / '.join(LABEL_COLUMNS)}). Found: {list(df.columns)}")
    text = df[text_cols].fillna("").astype(str).agg(". ".join, axis=1).str.strip(" .")
    out = pd.DataFrame({"text": text, "label": df[label_col].map(normalize_label), "source": path.name})
    kept = out[(out["text"] != "") & out["label"].notna()]
    skipped = len(out) - len(kept)
    print(f"  {path.name}: {len(kept)} rows" + (f" ({skipped} skipped: empty text or unknown label)" if skipped else ""))
    return kept


def load_training_data(path=config.TRAINING_DATA_DIR) -> pd.DataFrame:
    """All rows from one CSV, or from every CSV in a folder, balanced to MAX_ROWS_PER_LEVEL."""
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No .csv files in {path}")
    print(f"Training data from {path}:")
    df = pd.concat([_read_one(f) for f in files], ignore_index=True).drop_duplicates("text")

    # Cap every level, so a huge "normal" class does not swamp the rest.
    df = pd.concat([g.sample(min(len(g), config.MAX_ROWS_PER_LEVEL), random_state=config.RANDOM_SEED)
                    for _, g in df.groupby("label")], ignore_index=True)
    counts = df["label"].value_counts()
    print("  per level: " + ", ".join(f"{config.LEVEL_NAMES[l]} {counts.get(l, 0)}" for l in config.LEVELS))
    missing = [config.LEVEL_NAMES[l] for l in config.LEVELS if counts.get(l, 0) < 3]
    if missing:
        raise ValueError(f"Too few examples for: {', '.join(missing)} (need at least 3 each)")
    return df


def split_data(df: pd.DataFrame):
    """Stratified 70 / 15 / 15 split, as in Stage 1A. Returns (train_df, val_df, test_df)."""
    train_val, test = train_test_split(df, test_size=config.TEST_FRACTION, stratify=df["label"],
                                       random_state=config.RANDOM_SEED)
    val_share = config.VAL_FRACTION / (1 - config.TEST_FRACTION)
    train, val = train_test_split(train_val, test_size=val_share, stratify=train_val["label"],
                                  random_state=config.RANDOM_SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def bug_to_text(bug: dict, max_reports=3) -> str:
    """
    What the classifier reads for one bug: its title, place and what the players
    wrote. The training data is player-style text too, so the two look alike.
    """
    parts = [bug["title"]]
    if bug.get("location"):
        parts.append(f"in {bug['location']}")
    parts += [r["report"] for r in bug.get("reports", [])[:max_reports]]
    return ". ".join(p.strip(" .") for p in parts if p)
