"""
Finding and loading the two inputs, without being told where they are:
  - Stage 2's bug store (what Stage 3 runs on)
  - the synthetic dataset from Stage3_SyntheticData (what Stage 3 learns from),
    and splitting one game of it into train / validation / test
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import config


def _newest(paths, what, expected, hint):
    paths = list(dict.fromkeys(paths))
    if not paths:
        raise FileNotFoundError(f"No {what} found. Expected {expected}\n{hint}")
    return max(paths, key=lambda p: p.stat().st_mtime)


def _is_ours(path: Path) -> bool:
    return config.PROJECT_DIR.resolve() in path.resolve().parents


# ====================================================================== Stage 2 output
def _is_bug_store(path: Path) -> bool:
    """True if the file is a bug store written by stage2_merge.py."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return False
    return isinstance(data, dict) and isinstance(data.get("bugs"), list) and all(
        isinstance(b, dict) and {"bug_id", "title", "reports"} <= set(b) for b in data["bugs"])


def find_stage2_results() -> Path:
    """Stage 2's results/bugs.json; otherwise the newest bug store in a folder next to this one."""
    candidates = [config.STAGE2_RESULTS] if config.STAGE2_RESULTS.exists() else []
    candidates += [p for p in config.PROJECT_DIR.parent.glob("*/results/*.json") if not _is_ours(p)]
    return _newest([p for p in candidates if _is_bug_store(p)], "Stage 2 bug store", config.STAGE2_RESULTS,
                   "Run Stage 2 first (python stage2_merge.py), or pass --input.")


def load_stage2_bugs(path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["bugs"]


# ====================================================================== Synthetic data
def find_synthetic_dir() -> Path:
    """Stage3_SyntheticData/data/synthetic; otherwise the newest synthetic dataset next to this project."""
    candidates = [config.SYNTHETIC_DIR / "dataset.jsonl"] if (config.SYNTHETIC_DIR / "dataset.jsonl").exists() else []
    candidates += [p for p in config.PROJECT_DIR.parent.glob("*/data/synthetic/dataset.jsonl") if not _is_ours(p)]
    return _newest(candidates, "synthetic dataset", config.SYNTHETIC_DIR / "dataset.jsonl",
                   "Build it first: in Stage3_SyntheticData run  python -m stage3_synthetic.build").parent


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_synthetic(folder=None):
    """
    Returns (games, root_causes, folder):
        games        {game: [bug, ...]}    bugs look like Stage 2 bugs, plus their true root_causes
        root_causes  {rc_id: root cause}   the planted truth
    """
    folder = Path(folder) if folder else find_synthetic_dir()
    games = defaultdict(list)
    for bug in _read_jsonl(folder / "dataset.jsonl"):
        games[bug["game"]].append(bug)
    root_causes = {c["id"]: c for c in _read_jsonl(folder / "root_causes.jsonl")}
    return dict(games), root_causes, folder


def choose_game(games: dict, game=None) -> str:
    """The game asked for; or the only one there is; otherwise stop and list the choices."""
    if game:
        if game not in games:
            raise SystemExit(f"No synthetic data for game {game!r}. Available: {', '.join(sorted(games))}")
        return game
    if len(games) == 1:
        return next(iter(games))
    raise SystemExit("The synthetic data has several games. Choose the one you are getting reports about:\n"
                     + "\n".join(f"    --game {g}" for g in sorted(games)))


def split_by_bug(bugs: list[dict]):
    """
    Split one game's bugs into train / validation / test BY BUG, so every root cause
    of the catalog has bugs in train (for the examples) and, where it has enough bugs,
    in validation and test too.

    - single-cause bugs: split per root cause (at least one in validation and one in test
      when the root cause has MIN_BUGS_TO_SPLIT_A_CAUSE bugs or more; otherwise all in train)
    - two-cause bugs and standalone bugs (no cause): spread over the parts by the same fractions
    Returns {"train": [...], "validation": [...], "test": [...]}.
    """
    rng = random.Random(config.RANDOM_SEED)
    parts = {"train": [], "validation": [], "test": []}

    by_cause = defaultdict(list)
    others = []
    for bug in bugs:
        (by_cause[bug["root_causes"][0]] if len(bug["root_causes"]) == 1 else others).append(bug)
    for rc in sorted(by_cause):
        group = sorted(by_cause[rc], key=lambda b: b["bug_id"])
        rng.shuffle(group)
        n = len(group)
        if n < config.MIN_BUGS_TO_SPLIT_A_CAUSE:
            parts["train"] += group
            continue
        n_test = max(1, round(n * config.TEST_FRACTION))
        n_val = max(1, round(n * config.VAL_FRACTION))
        parts["test"] += group[:n_test]
        parts["validation"] += group[n_test:n_test + n_val]
        parts["train"] += group[n_test + n_val:]

    for bug in sorted(others, key=lambda b: b["bug_id"]):
        r = rng.random()
        parts["test" if r < config.TEST_FRACTION else
              "validation" if r < config.TEST_FRACTION + config.VAL_FRACTION else "train"].append(bug)
    return parts
