"""
Finding and loading Stage 4's input without being told where it is:
Stage 3's root-cause list, and the Stage 2 bugs it was built from (for the report texts).
"""
import csv
import json
from pathlib import Path

import config


def _is_ours(path: Path) -> bool:
    return config.PROJECT_DIR.resolve() in path.resolve().parents


def _is_stage3_output(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return False
    return isinstance(data, dict) and {"root_causes", "unknown", "bugs"} <= set(data)


def find_stage3_results() -> Path:
    """Stage 3's results/root_causes.json; otherwise the newest Stage 3 output next to this project."""
    candidates = [config.STAGE3_RESULTS] if config.STAGE3_RESULTS.exists() else []
    candidates += [p for p in config.PROJECT_DIR.parent.glob("*/results/*.json") if not _is_ours(p)]
    candidates = [p for p in dict.fromkeys(candidates) if _is_stage3_output(p)]
    if not candidates:
        raise FileNotFoundError(f"No Stage 3 results found. Expected {config.STAGE3_RESULTS}\n"
                                f"Run Stage 3 first (python stage3_root_cause.py --game <game>), or pass --input.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def load_stage2_reports(stage3: dict, stage2_file=None):
    """
    Returns ({bug_id: Stage 2 bug with its reports}, the file). Stage 3 records which Stage 2 file it read;
    use that, or the file given, or ../Stage2/results/bugs.json.
    """
    candidates = [stage2_file, stage3.get("source"), config.PROJECT_DIR.parent / "Stage2" / "results" / "bugs.json"]
    path = next((Path(p) for p in candidates if p and Path(p).exists()), None)
    if path is None:
        raise FileNotFoundError("Cannot find the Stage 2 bugs (needed for the report texts). Pass --stage2.")
    bugs = {b["bug_id"]: b for b in json.loads(path.read_text(encoding="utf-8"))["bugs"]}
    missing = [b["bug_id"] for b in stage3["bugs"] if b["bug_id"] not in bugs]
    if missing:
        raise SystemExit(f"Stage 3 lists bugs that are not in {path} ({', '.join(missing[:5])}). "
                         f"Stage 2 was probably rebuilt: run Stage 3 again first.")
    return bugs, path


def load_overrides(path=config.OVERRIDES_FILE) -> dict:
    """Severities set by hand: {bug_id: level}. Empty if the file does not exist."""
    from .data import normalize_label
    path = Path(path)
    if not path.exists():
        return {}
    overrides = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("bug_id") and row.get("severity"):
                level = normalize_label(row["severity"])
                if level is None:
                    raise ValueError(f"{path.name}: unknown severity {row['severity']!r} for {row['bug_id']}")
                overrides[row["bug_id"].strip()] = level
    return overrides
