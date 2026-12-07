"""Load reports and make reproducible, component-preserving data splits."""
import hashlib
import json
import re
import unicodedata
import uuid
from pathlib import Path

import pandas as pd
from jsonschema import validate
from sklearn.model_selection import GroupShuffleSplit

import config

_ID_NAMESPACE = uuid.UUID("8907af90-581d-4c55-98a5-62c4588ce153")
_SPLITS = ("train", "validation", "test")


def dataset_fingerprint(path) -> str:
    """Content-address a dataset when it has no explicitly managed version."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _uuid(value, field, row_number):
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, AttributeError, TypeError) as error:
        raise ValueError(f"{field} at CSV row {row_number} must be a UUID") from error


def _normalized_text(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\W+", " ", normalized).strip()


def load_reports(path=config.CLASSIFIER_DATA, dataset_version=None) -> pd.DataFrame:
    """
    Load `text,label` rows, optionally with stable `report_id` and `group_id`.

    Equal normalized text is grouped automatically. Paraphrases, revisions,
    translations, and known same-bug reports must share an explicit group_id.
    """
    path = Path(path)
    df = pd.read_csv(path, keep_default_na=False)
    required = {"text", "label"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing columns in {path}: {sorted(missing_columns)}")

    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    if (df["text"] == "").any():
        raise ValueError(f"Empty report text in {path}")
    if (df["label"] == "").any():
        raise ValueError(f"Empty label in {path}")

    unknown = set(df["label"]) - set(config.LABELS)
    if unknown:
        raise ValueError(f"Unknown labels in {path}: {sorted(unknown)}. Allowed: {config.LABELS}")
    if df.empty:
        raise ValueError(f"No reports found in {path}")
    missing_labels = set(config.LABELS) - set(df["label"])
    if missing_labels:
        raise ValueError(f"Dataset is missing required labels: {sorted(missing_labels)}")

    version = dataset_version or dataset_fingerprint(path)
    if "report_id" in df.columns:
        if any(not value for value in df["report_id"]):
            raise ValueError("report_id values must not be empty")
        df["report_id"] = [
            _uuid(value, "report_id", index + 2)
            for index, value in enumerate(df["report_id"])
        ]
    else:
        df["report_id"] = [
            str(uuid.uuid5(_ID_NAMESPACE, f"report:{version}:{index}"))
            for index in range(len(df))
        ]
    if df["report_id"].duplicated().any():
        duplicates = df.loc[df["report_id"].duplicated(), "report_id"].tolist()
        raise ValueError(f"Duplicate report_id values: {duplicates}")

    group_ids = []
    for index, row in df.iterrows():
        explicit_group = row.get("group_id", "")
        group_key = (
            f"provided:{explicit_group.strip()}"
            if explicit_group.strip()
            else f"text:{_normalized_text(row['text'])}"
        )
        group_ids.append(str(uuid.uuid5(_ID_NAMESPACE, f"group:{group_key}")))
    df["_group_uuid"] = group_ids
    df.attrs["dataset_version"] = version
    return df


def _split_score(indices, labels, fraction):
    """Score size and per-class deviations from a requested sample fraction."""
    total = len(labels)
    selected = labels.iloc[indices]
    size_error = abs(len(indices) / total - fraction)
    class_errors = []
    for label in config.LABELS:
        total_count = int((labels == label).sum())
        if total_count:
            class_fraction = int((selected == label).sum()) / total_count
            class_errors.append(abs(class_fraction - fraction))
    return size_error + (sum(class_errors) / len(class_errors) if class_errors else 0.0)


def _best_group_holdout(frame, fraction, seed):
    groups = frame["_group_uuid"].to_numpy()
    if len(set(groups)) < 2:
        raise ValueError("At least two independent groups are required for each split step")

    splitter = GroupShuffleSplit(
        n_splits=config.SPLIT_SEARCH_TRIALS,
        test_size=fraction,
        random_state=seed,
    )
    labels = frame["label"].reset_index(drop=True)
    best_indices, best_score = None, float("inf")
    for _, selected in splitter.split(frame, labels, groups):
        score = _split_score(selected, labels, fraction)
        if score < best_score:
            best_indices, best_score = selected, score
    return set(best_indices)


def _make_splits(df, seed):
    if len(set(df["_group_uuid"])) < 3:
        raise ValueError("At least three independent groups are required for train/validation/test")

    test_indices = _best_group_holdout(df, config.TEST_FRACTION, seed)
    test_mask = [index in test_indices for index in range(len(df))]
    train_val = df.loc[[not selected for selected in test_mask]].reset_index(drop=True)
    test = df.loc[test_mask].reset_index(drop=True)

    validation_share = config.VAL_FRACTION / (1 - config.TEST_FRACTION)
    val_indices = _best_group_holdout(train_val, validation_share, seed + 1)
    val_mask = [index in val_indices for index in range(len(train_val))]
    train = train_val.loc[[not selected for selected in val_mask]].reset_index(drop=True)
    validation = train_val.loc[val_mask].reset_index(drop=True)
    return train, validation, test


def _manifest_groups(df, assignments):
    result = []
    for group_id, members in df.groupby("_group_uuid", sort=True):
        result.append({
            "group_id": group_id,
            "split": assignments[group_id],
            "member_ids": members["report_id"].tolist(),
        })
    return result


def split_reports(
    df: pd.DataFrame,
    manifest_path=None,
    dataset_version=None,
    seed=config.RANDOM_SEED,
):
    """
    Return (train, validation, test, manifest); an existing manifest is immutable.

    Supplying `manifest_path` persists the assignment. A changed dataset, group
    membership, or seed fails validation instead of silently moving the test set.
    """
    version = dataset_version or df.attrs.get("dataset_version", "unspecified")
    manifest_path = Path(manifest_path) if manifest_path else None
    manifest = None

    if manifest_path and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate(instance=manifest, schema=json.loads(config.SPLIT_MANIFEST_SCHEMA.read_text(encoding="utf-8")))
        if manifest["dataset_version"] != version:
            raise ValueError(
                f"Split manifest is locked to dataset {manifest['dataset_version']}; "
                f"received {version}. Use a new manifest path for a new dataset version."
            )
        if manifest["seed"] != seed:
            raise ValueError("Split manifest seed differs; use the existing seed or a new manifest path")
        current = {
            group_id: tuple(group["report_id"].tolist())
            for group_id, group in df.groupby("_group_uuid", sort=True)
        }
        locked = {group["group_id"]: tuple(group["member_ids"]) for group in manifest["groups"]}
        if current != locked:
            raise ValueError("Split manifest group membership differs from the current dataset")
        assignments = {group["group_id"]: group["split"] for group in manifest["groups"]}
    else:
        train, validation, test = _make_splits(df, seed)
        assignments = {}
        for split_name, split_frame in zip(_SPLITS, (train, validation, test)):
            assignments.update({group_id: split_name for group_id in split_frame["_group_uuid"].unique()})
        manifest = {
            "schema_version": "1.0.0",
            "dataset_version": version,
            "split_method": "seeded repeated GroupShuffleSplit; best size/class balance; groups kept intact",
            "seed": seed,
            "groups": _manifest_groups(df, assignments),
        }
        validate(instance=manifest, schema=json.loads(config.SPLIT_MANIFEST_SCHEMA.read_text(encoding="utf-8")))
        if manifest_path:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    frames = {
        split_name: df.loc[df["_group_uuid"].map(assignments) == split_name]
        .drop(columns=["_group_uuid"]).reset_index(drop=True)
        for split_name in _SPLITS
    }
    if any(frame.empty for frame in frames.values()):
        raise ValueError("The locked group split produced an empty partition")
    missing_training_labels = set(config.LABELS) - set(frames["train"]["label"])
    if missing_training_labels:
        raise ValueError(
            "Training split is missing required labels after keeping groups intact: "
            f"{sorted(missing_training_labels)}"
        )
    return frames["train"], frames["validation"], frames["test"], manifest
