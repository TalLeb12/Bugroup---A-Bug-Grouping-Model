"""
Export the current list (Stage 4's output) as files for the raters to fill in.

Run from the project folder:
    python -m urgency.export_for_rating
Writes data/rankings/bugs_<game>.csv and root_causes_<game>.csv, in random order, with
an empty rank_<rater> and level_<rater> column for every rater in config.RATERS.
Each rater fills in their own columns without looking at the others (README, section 4).
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

import config
from .inputs import find_stage4_results


def main():
    parser = argparse.ArgumentParser(description="Export bugs and root causes for manual ranking")
    parser.add_argument("--input", help="Stage 4 results (default: found automatically)")
    parser.add_argument("--overwrite", action="store_true", help="Replace files that already exist")
    args = parser.parse_args()

    input_file = Path(args.input) if args.input else find_stage4_results()
    stage4 = json.loads(input_file.read_text(encoding="utf-8"))
    game = stage4.get("game") or "game"
    rng = random.Random(config.RANDOM_SEED)
    empty = {f"{kind}_{r}": "" for r in config.RATERS for kind in ("rank", "level")}

    bugs = [{"item_id": b["bug_id"], "title": b["title"], "severity": b["severity"],
             "report_count": b["report_count"], "split": "", **empty} for b in stage4["bugs"]]
    causes = [{"item_id": c["rc_id"], "name": c["name"],
               "bugs": "|".join(f"{b['severity']}:{b['report_count']}" for b in c["bugs"]),
               "titles": " / ".join(b["title"] for b in c["bugs"]),
               "split": "", **empty} for c in stage4["root_causes"] if c["bug_count"] >= 2]

    config.RANKINGS_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in [(f"bugs_{game}.csv", bugs), (f"root_causes_{game}.csv", causes)]:
        path = config.RANKINGS_DIR / name
        if path.exists() and not args.overwrite:
            print(f"{path} already exists: not replaced (use --overwrite)")
            continue
        rng.shuffle(rows)   # random order, so the raters are not led by the system's ranking
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
        print(f"Wrote {len(rows)} items to {path}")
    print("Each rater fills in rank_<name> (1 = most urgent) and level_<name> (low / medium / high).")


if __name__ == "__main__":
    main()
