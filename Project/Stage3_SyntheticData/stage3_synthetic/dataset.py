"""
Combine every game's bugs into one dataset file, and show what each game holds.

No train / validation / test split is made here. Stage 3 is trained for one game at a
time: its root causes become Stage 3's catalog, and it splits that game's bugs by bug itself:
    python -m root_cause.train --game <game>      (in the Stage3 folder)
"""
import json
from collections import Counter

import config


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def combine_games():
    """Read data/synthetic/<game>/ for every finished game and write the combined dataset."""
    game_dirs = sorted(d for d in config.SYNTHETIC_DIR.iterdir() if (d / "bugs.jsonl").exists())
    if not game_dirs:
        print("No finished games to combine yet.")
        return

    all_bugs, all_causes = [], []
    for game_dir in game_dirs:
        bugs = _read_jsonl(game_dir / "bugs.jsonl")
        counts = Counter(c for bug in bugs for c in bug["root_causes"])
        causes = json.loads((game_dir / "root_causes.json").read_text(encoding="utf-8"))
        all_bugs += bugs
        all_causes += [{**cause, "bug_count": counts[cause["id"]]} for cause in causes]

    out = config.SYNTHETIC_DIR
    (out / "dataset.jsonl").write_text("\n".join(json.dumps(b, ensure_ascii=False) for b in all_bugs) + "\n",
                                       encoding="utf-8")
    (out / "root_causes.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in all_causes) + "\n",
                                           encoding="utf-8")

    # ---- summary
    print(f"\n=== Synthetic dataset: {len(game_dirs)} game{'s' if len(game_dirs) != 1 else ''} ===")
    print(f"{'game':<24} {'root causes':>11} {'bugs':>5} {'single':>7} {'multi':>6} {'standalone':>11} {'reports':>8}")
    for game_dir in game_dirs:
        bugs = [b for b in all_bugs if b["game"] == game_dir.name]
        kinds = Counter(b["kind"] for b in bugs)
        n_causes = sum(c["game"] == game_dir.name for c in all_causes)
        print(f"{game_dir.name:<24} {n_causes:>11} {len(bugs):>5} {kinds['single']:>7} {kinds['multi']:>6} "
              f"{kinds['standalone']:>11} {sum(len(b['reports']) for b in bugs):>8}")
        if kinds["single"] < 3 * n_causes:
            print(f"  {game_dir.name}: Stage 3 needs at least 3 single-cause bugs per root cause to test it; "
                  f"10 per cause gives 2 test bugs each (BUGS_PER_ROOT_CAUSE in config.py, then --redo)")
        if kinds["standalone"] == 0:
            print(f"  {game_dir.name}: no standalone bugs, so Stage 3 has no example of when to answer Unknown. "
                  f"See dropped_bugs.jsonl")

    unused = [c["id"] for c in all_causes if c["bug_count"] == 0]
    if unused:
        print(f"Root causes with no bugs left after quality control: {', '.join(unused)}")
    print("\nStage 3 trains on ONE game: its root causes become the catalog, its bugs are split by bug:"
          "\n    in Stage3/:  python -m root_cause.train --game <game>")
    print(f"\nSaved {out / 'dataset.jsonl'} and {out / 'root_causes.jsonl'}")
