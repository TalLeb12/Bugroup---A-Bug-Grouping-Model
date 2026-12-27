"""
Build synthetic Stage 3 data from free-text game descriptions.

    game description (data/games/<game>.txt)
        │  step 1  LLM: what could go wrong in this game?
        ▼
    root causes                                  data/synthetic/<game>/root_causes.json
        │  step 2  LLM: bugs each cause produces, written as player reports
        ▼
    bugs: single cause · two causes · standalone data/synthetic/<game>/generated_bugs.jsonl
        │  step 3  quality control: near-identical filter, LLM check, sample for hand review
        ▼
    clean bugs                                   data/synthetic/<game>/bugs.jsonl
        │  all games together (Stage 3 later trains on one game, split by bug)
        ▼
    dataset                                      data/synthetic/dataset.jsonl + root_causes.jsonl

Each step's output is saved. Running again skips the steps that are already done,
so you can stop after step 1, read or edit root_causes.json by hand, and continue.

Run from the project folder:
    python -m stage3_synthetic.build                          (every game in data/games/)
    python -m stage3_synthetic.build --game space_station     (one game)
    python -m stage3_synthetic.build --stop-after root_causes (step 1 only, to check them first)
    python -m stage3_synthetic.build --generator ollama --checker claude
    python -m stage3_synthetic.build --no-check               (skip the LLM check)
    python -m stage3_synthetic.build --redo                   (generate everything again)
    python -m stage3_synthetic.build --combine-only           (only rebuild dataset.jsonl)
"""
import argparse
import json
import random
import shutil

import config
from .dataset import combine_games
from .extract import extract_root_causes
from .generate import generate_bugs
from .llm_clients import get_llm_client
from .quality import apply_checks, check_bugs, drop_near_duplicates, write_review_sample

BACKENDS = ["ollama", "claude", "openai"]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_game(game_file, generator, checker, stop_after=None, redo=False):
    game_id = game_file.stem
    description = game_file.read_text(encoding="utf-8").strip()
    out = config.SYNTHETIC_DIR / game_id
    if redo and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    # A fixed seed per game: the same plan (personas, report counts) every run.
    rng = random.Random(f"{config.RANDOM_SEED}-{game_id}")
    print(f"\n##### {game_id}")

    # ---- Step 1: root causes
    causes_file = out / "root_causes.json"
    if causes_file.exists():
        root_causes = json.loads(causes_file.read_text(encoding="utf-8"))
        print(f"step 1: using {len(root_causes)} root causes from {causes_file.name}")
    else:
        print("step 1: extracting root causes ...", flush=True)
        root_causes = extract_root_causes(generator, game_id, description, config.ROOT_CAUSES_PER_GAME)
        causes_file.write_text(json.dumps(root_causes, indent=2, ensure_ascii=False), encoding="utf-8")
    for cause in root_causes:
        print(f"  {cause['id']}  {cause['name']}  [{cause['system']}]")
    if stop_after == "root_causes":
        print(f"stopped after step 1. Read or edit {causes_file}, then run again to continue.")
        return

    # ---- Step 2: bugs
    generated_file = out / "generated_bugs.jsonl"
    if generated_file.exists():
        bugs = read_jsonl(generated_file)
        print(f"step 2: using {len(bugs)} bugs from {generated_file.name}")
    else:
        print("step 2: generating bugs ...", flush=True)
        bugs, failures = generate_bugs(generator, game_id, description, root_causes, rng)
        write_jsonl(generated_file, bugs)
        if failures:
            write_jsonl(out / "generation_failures.jsonl", failures)
            print(f"  {len(failures)} problems while generating, see generation_failures.jsonl")
    if stop_after == "bugs":
        print(f"stopped after step 2. Read {generated_file}, then run again to continue.")
        return

    # ---- Step 3: quality control
    print("step 3: quality control ...", flush=True)
    kept, dropped_similar = drop_near_duplicates(bugs)
    dropped_check = []
    if checker is not None:
        checks = check_bugs(checker, root_causes, kept, out / "quality_checks.jsonl")
        kept, dropped_check = apply_checks(kept, checks)
    else:
        kept = [{**bug, "quality_check": None} for bug in kept]
    kept = [{**bug, "report_count": len(bug["reports"])} for bug in kept]

    write_jsonl(out / "bugs.jsonl", kept)
    write_jsonl(out / "dropped_bugs.jsonl", dropped_similar + dropped_check)
    write_review_sample(kept, root_causes, out / "review_sample.csv", config.REVIEW_SAMPLE_SIZE, rng)

    unchecked = sum(b["quality_check"] is None for b in kept) if checker is not None else 0
    print(f"  generated {len(bugs)} | dropped as near-identical {len(dropped_similar)} | "
          f"dropped by the check {len(dropped_check)} | kept {len(kept)}"
          + (f" ({unchecked} could not be checked)" if unchecked else ""))
    print(f"  saved {out / 'bugs.jsonl'}\n  check a sample by hand: {out / 'review_sample.csv'}")


def main():
    parser = argparse.ArgumentParser(description="Build synthetic Stage 3 data from game descriptions")
    parser.add_argument("--game", help="Only this game (file name in data/games/, without .txt)")
    parser.add_argument("--generator", choices=BACKENDS, default=config.GENERATOR_BACKEND)
    parser.add_argument("--generator-model", default=None, help="Override the model name from config.py")
    parser.add_argument("--checker", choices=BACKENDS, default=config.CHECKER_BACKEND)
    parser.add_argument("--checker-model", default=None, help="Override the model name from config.py")
    parser.add_argument("--no-check", action="store_true", help="Skip the LLM quality check")
    parser.add_argument("--stop-after", choices=["root_causes", "bugs"], help="Stop after this step")
    parser.add_argument("--redo", action="store_true", help="Delete the game's saved steps and start over")
    parser.add_argument("--combine-only", action="store_true", help="Only rebuild the combined dataset")
    args = parser.parse_args()

    config.SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    if not args.combine_only:
        game_files = sorted(config.GAMES_DIR.glob("*.txt"))
        if args.game:
            game_files = [f for f in game_files if f.stem == args.game]
        if not game_files:
            parser.error(f"no game descriptions found in {config.GAMES_DIR}"
                         + (f" named {args.game}.txt" if args.game else ""))

        generator = get_llm_client(args.generator, args.generator_model, config.GENERATOR_TEMPERATURE)
        checker = None
        if config.QUALITY_CHECK and not args.no_check:
            checker = get_llm_client(args.checker, args.checker_model, config.CHECKER_TEMPERATURE)
            if (args.checker, args.checker_model) == (args.generator, args.generator_model):
                print("note: the checker is the same model as the generator, so the check is weaker "
                      "(a model rarely catches its own mistakes).")

        for game_file in game_files:
            build_game(game_file, generator, checker, args.stop_after, args.redo)

    combine_games()


if __name__ == "__main__":
    main()
