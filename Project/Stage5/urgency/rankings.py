"""
The manual rankings used for calibration (proposal: "a manual ranking by 3 raters").

Two kinds of file in data/rankings/ (names start with "bugs" or "root_causes"):

  bugs*.csv          item_id, title, severity, report_count, [split], rank_<rater>..., [level_<rater>...]
  root_causes*.csv   item_id, name, bugs, [split], rank_<rater>..., [level_<rater>...]
                     bugs = the bugs under it as "severity:reports" joined by "|", e.g. "very_high:9|low:3"

rank_<rater>: 1 = most urgent. level_<rater> (optional): low / medium / high.
Rows a rater has not ranked yet are skipped. Items without a split are divided into
validation and test at random (config.VALIDATION_SHARE).
"""
import random

import pandas as pd

import config


def rater_columns(df, prefix):
    return [c for c in df.columns if c.startswith(prefix)]


def parse_bugs(text: str):
    """'very_high:9|low:3' -> [("very_high", 9), ("low", 3)]"""
    out = []
    for part in str(text).split("|"):
        severity, reports = part.strip().rsplit(":", 1)
        out.append((severity.strip().lower().replace(" ", "_"), int(reports)))
    return out


def load_rankings(kind: str):
    """All rated items of one kind ('bugs' or 'root_causes'), or None if there are none."""
    files = sorted(config.RANKINGS_DIR.glob(f"{kind}*.csv"))
    frames = []
    for path in files:
        df = pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]
        ranks = rater_columns(df, "rank_")
        df = df.dropna(subset=ranks, how="any") if ranks else df.iloc[0:0]
        if df.empty:
            print(f"  {path.name}: not ranked yet, skipped")
            continue
        print(f"  {path.name}: {len(df)} items, {len(ranks)} raters")
        df["file"] = path.name
        frames.append(df)
    if not frames:
        return None
    # The starter files are simulated: once real rankings exist, never mix the two.
    real = [f for f in frames if "simulated" not in f["file"].iloc[0]]
    if real and len(real) < len(frames):
        print("  real rankings found: the simulated starter file is ignored")
        frames = real
    df = pd.concat(frames, ignore_index=True)

    # Validation / test split for items that do not have one.
    rng = random.Random(config.RANDOM_SEED)
    if "split" not in df.columns:
        df["split"] = None
    df["split"] = [s if s in ("validation", "test") else
                   ("validation" if rng.random() < config.VALIDATION_SHARE else "test") for s in df["split"]]
    return df


def consensus_rank(df) -> pd.Series:
    """The raters' average rank: lower = more urgent."""
    return df[rater_columns(df, "rank_")].mean(axis=1)


def majority_level(df):
    """The level most raters gave (a tie goes to the middle value), or None if no levels were given."""
    columns = rater_columns(df, "level_")
    if not columns:
        return None
    order = config.URGENCY_LEVELS

    def vote(row):
        values = [str(v).strip().lower() for v in row if str(v).strip().lower() in order]
        if not values:
            return None
        counts = {lvl: values.count(lvl) for lvl in order}
        best = max(counts.values())
        tied = [lvl for lvl in order if counts[lvl] == best]
        return tied[len(tied) // 2]
    return df[columns].apply(vote, axis=1)
