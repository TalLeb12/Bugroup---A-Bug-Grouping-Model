"""
Bugroup - the whole pipeline in one command.

Runs report.txt (one player report per line) through all five stages, in order:

    1 Triage        accepted / rejected (spam) / review          Stage1/stage1_triage.py
    2 Bug merging   identical reports -> one bug with a count     Stage2/stage2_merge.py
    3 Root causes   bug -> known root causes, or Unknown          Stage3/stage3_root_cause.py
    4 Severity      LOW ... VERY HIGH per bug and root cause      Stage4/stage4_severity.py
    5 Urgency       the final list, most urgent first             Stage5/stage5_urgency.py

Each stage runs in its own folder with its own settings and saves its results in
its own results/ folder, exactly as when you run it by hand. This file only runs
them one after another, passes each stage's output to the next, and shows a summary.

Run from the Project folder:
    python run_pipeline.py                         (report.txt, LLM from the stages' config)
    python run_pipeline.py --game ember_hollow     (the game Stage 3 was trained for)
    python run_pipeline.py --backend claude        (the LLM for stages 1, 2 and 3)
    python run_pipeline.py --file other_reports.txt
    python run_pipeline.py --stage1 baseline        (choose a model by its folder in saved_models/)
    python run_pipeline.py --keep                  (add to the existing bugs and root causes)
    python run_pipeline.py --setup                 (train the quick models that are missing)
    python run_pipeline.py --check                 (only check that everything is ready)
    python run_pipeline.py --ui                    (open the browser interface: pipeline_ui.py)
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
REPORT_FILE = PROJECT_DIR / "report.txt"
KEYS_FILE = PROJECT_DIR / "api_keys.env"   # Claude / OpenAI keys, see the file itself

NAMES = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "very_high": "VERY HIGH"}


# ====================================================================== API keys
def load_api_keys():
    """
    Read api_keys.env into the environment, so every stage started from here gets the keys.
    A key that is already set in the environment wins.
    """
    if not KEYS_FILE.exists():
        return
    for line in KEYS_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if value and not os.environ.get(key.strip()):
            os.environ[key.strip()] = value


load_api_keys()


# ====================================================================== the stages
def stage_dir(n: int) -> Path:
    return PROJECT_DIR / f"Stage{n}"


def results_file(n: int) -> Path:
    return stage_dir(n) / "results" / {1: "triage_results.json", 2: "bugs.json", 3: "root_causes.json",
                                       4: "severity.json", 5: "urgency.json"}[n]


def _trained(folder: Path, meta_file: str) -> bool:
    return (folder / meta_file).exists()


# Which trained model each stage uses: the first of these that exists in its saved_models/ folder.
# Models trained on the real game (Minecraft) come first, then fine-tuned ones, then the quick ones.
MODEL_ORDER = {
    1: ["minecraft_transformer", "minecraft_baseline", "transformer", "baseline"],
    2: ["bge_base_finetuned", "transformer", "bge_base_pretrained", "baseline"],
    4: ["transformer", "tfidf", "rules"],
}
CHOSEN = {}     # stage -> folder, from --stage1 / --stage2 / --stage4


def best_model(n: int) -> Path | None:
    """The model a stage uses: the one chosen with --stageN, else the first trained one in MODEL_ORDER."""
    if CHOSEN.get(n):
        return CHOSEN[n]
    meta = "bugroup_meta.json"
    for name in MODEL_ORDER[n]:
        folder = stage_dir(n) / "saved_models" / name
        if _trained(folder, meta):
            return folder
    return None


def trained_games() -> list[dict]:
    """Stage 3 classifiers: [{"game", "backend", "folder"}]."""
    out = []
    for settings_file in sorted((stage_dir(3) / "saved_models").glob("*/classifier.json")):
        settings = json.loads(settings_file.read_text(encoding="utf-8"))
        out.append({"game": settings["game"], "backend": settings["backend"], "folder": settings_file.parent})
    return out


STAGES = [
    {"n": 1, "name": "Triage", "what": "valid bug, spam or missing info"},
    {"n": 2, "name": "Bug merging", "what": "identical reports become one bug"},
    {"n": 3, "name": "Root causes", "what": "each bug classified into the game's known root causes"},
    {"n": 4, "name": "Severity", "what": "LOW to VERY HIGH, per bug and root cause"},
    {"n": 5, "name": "Urgency", "what": "the final list, most urgent first"},
]


def stage_command(n: int, options: dict) -> list[str]:
    """The exact command for one stage, as you would type it in that stage's folder."""
    py = [sys.executable]
    backend = ["--backend", options["backend"]] if options.get("backend") else []
    fresh = [] if options.get("keep") else ["--fresh"]
    if n == 1:
        return py + ["stage1_triage.py", "--file", str(options["file"]), "--classifier", str(best_model(1))] + backend
    if n == 2:
        return py + ["stage2_merge.py", "--input", str(results_file(1)), "--embedder", str(best_model(2))] \
            + backend + fresh
    if n == 3:
        game = ["--game", options["game"]] if options.get("game") else []
        return py + ["stage3_root_cause.py", "--input", str(results_file(2))] + game + backend + fresh
    if n == 4:
        return py + ["stage4_severity.py", "--input", str(results_file(3)), "--classifier", str(best_model(4))]
    return py + ["stage5_urgency.py", "--input", str(results_file(4))]


def run_stage(n: int, options: dict, on_line=None) -> tuple[bool, str]:
    """
    Run one stage in its own folder. Returns (worked, everything it printed).
    on_line(text) is called for every printed line, to show progress live.
    """
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}   # Windows: keep "·" and "—" printable
    process = subprocess.Popen(stage_command(n, options), cwd=stage_dir(n), env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    lines = []
    for line in process.stdout:
        lines.append(line)
        if on_line:
            on_line(line.rstrip("\n"))
    process.wait()
    return process.returncode == 0, "".join(lines)


# ====================================================================== checks
def llm_problem(backend: str | None) -> str | None:
    """None if the LLM looks reachable, otherwise what to do."""
    backend = backend or "ollama"   # the stages' default
    if backend == "ollama":
        try:
            urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3)
            return None
        except OSError:
            return "Ollama is not running: start it (the Ollama app, or `ollama serve`)."
    key = {"claude": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}[backend]
    return None if os.environ.get(key) else f"no {key}: paste it into {KEYS_FILE.name} (in the Project folder)."


def check_setup(options: dict) -> list[dict]:
    """Everything the run needs: [{"what", "ok", "fix"}]."""
    checks = []

    def add(what, ok, fix=""):
        checks.append({"what": what, "ok": ok, "fix": fix})

    for n in range(1, 6):
        add(f"Stage{n} folder", stage_dir(n).is_dir(), f"put the Stage{n} folder in {PROJECT_DIR}")
    report = Path(options["file"])
    lines = [l for l in report.read_text(encoding="utf-8").splitlines() if l.strip()] if report.exists() else []
    add(f"{report.name}: {len(lines)} reports", bool(lines), f"write reports in {report.name}, one per line")

    for n, label, train in [(1, "Stage 1 classifier", "in Stage1/: python -m stage1a_classifier.train --model baseline"),
                            (2, "Stage 2 embedder", "in Stage2/: python -m stage2a_embedder.train --model baseline"),
                            (4, "Stage 4 severity classifier", "in Stage4/: python -m severity.train --model tfidf")]:
        model = best_model(n) if stage_dir(n).is_dir() else None
        add(f"{label}" + (f" ({model.name})" if model else ""), model is not None,
            f"{train}   (or: python run_pipeline.py --setup)")

    games = trained_games() if stage_dir(3).is_dir() else []
    wanted = [g for g in games if (not options.get("game") or g["game"] == options["game"])
              and (not options.get("backend") or g["backend"] == options["backend"])]
    if len(wanted) == 1:
        add(f"Stage 3 classifier ({wanted[0]['game']}, {wanted[0]['backend']})", True)
    elif not wanted:
        add("Stage 3 classifier" + (f" for {options['game']}" if options.get("game") else ""), False,
            "in Stage3/: python -m root_cause.train --game <game>" + (
                f" --backend {options['backend']}" if options.get("backend") else ""))
    else:
        add("Stage 3 classifier: several trained, choose one", False,
            "add " + " or ".join(f"--game {g['game']} --backend {g['backend']}" for g in wanted))

    problem = llm_problem(options.get("backend"))
    add(f"LLM ({options.get('backend') or 'ollama'})", problem is None, problem or "")
    return checks


def setup_quick_models(say=print):
    """Train the models that take seconds (stages 1, 2, 4). Stage 3 needs the LLM, so it is left to you."""
    jobs = [(1, [sys.executable, "-m", "stage1a_classifier.train", "--model", "baseline"]),
            (2, [sys.executable, "-m", "stage2a_embedder.train", "--model", "baseline"]),
            (4, [sys.executable, "-m", "severity.train", "--model", "tfidf"])]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    for n, command in jobs:
        if best_model(n) is not None:
            say(f"Stage {n}: already trained ({best_model(n).name})")
            continue
        say(f"Stage {n}: training {' '.join(command[3:])} ...")
        result = subprocess.run(command, cwd=stage_dir(n), env=env, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        say(f"Stage {n}: {'done' if result.returncode == 0 else 'FAILED'}")
        if result.returncode != 0:
            say(result.stdout[-2000:] + result.stderr[-2000:])
    say("Stage 3 is trained per game with the LLM:  in Stage3/: python -m root_cause.train --game <game>")


# ====================================================================== results
def load_results() -> dict:
    """The latest results of every stage that has some: {1: ..., 2: ..., ...}."""
    out = {}
    for n in range(1, 6):
        path = results_file(n)
        if path.exists():
            out[n] = json.loads(path.read_text(encoding="utf-8"))
    return out


def stage_summary(n: int, results: dict) -> str:
    """One line per stage, for the progress list."""
    data = results.get(n)
    if data is None:
        return "no results"
    if n == 1:
        count = {d: sum(r["decision"] == d for r in data) for d in ("accepted", "rejected", "review")}
        return (f"{len(data)} reports: {count['accepted']} accepted · {count['rejected']} rejected · "
                f"{count['review']} review")
    if n == 2:
        bugs = data["bugs"]
        reports = sum(b["report_count"] for b in bugs)
        return f"{reports} reports -> {len(bugs)} bugs ({reports - len(bugs)} merged)"
    if n == 3:
        shared = sum(c["bug_count"] >= 2 for c in data["root_causes"])
        return (f"{shared} root causes shared by 2+ bugs · "
                f"{len(data['root_causes']) - shared} single-bug · {len(data['unknown'])} unknown")
    if n == 4:
        count = {lvl: sum(b["severity"] == lvl for b in data["bugs"]) for lvl in NAMES}
        return " · ".join(f"{count[l]} {NAMES[l]}" for l in reversed(list(NAMES)) if count[l])
    top = data["root_causes"][0] if data["root_causes"] else None
    return f"most urgent root cause: {top['name']} ({NAMES[top['urgency_level']]})" if top else \
        f"{len(data['bugs'])} bugs ranked"


# ====================================================================== the terminal
class Style:
    def __init__(self, color=True):
        self.on = color

    def __call__(self, text, code):
        return f"\033[{code}m{text}\033[0m" if self.on else str(text)

    def bold(self, t): return self(t, "1")
    def dim(self, t): return self(t, "2")
    def green(self, t): return self(t, "32")
    def red(self, t): return self(t, "31")
    def yellow(self, t): return self(t, "33")
    def cyan(self, t): return self(t, "36")

    def level(self, level, text=None):
        text = text or NAMES.get(level, level.upper())
        return self(text, {"very_high": "1;31", "high": "31", "medium": "33", "low": "32"}.get(level, "0"))


def section(s: Style, title: str):
    print("\n" + s.bold(s.cyan(f"── {title} ")) + s.cyan("─" * max(0, 68 - len(title))))


def short(text, n=70):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + "…"


def print_details(s: Style, results: dict):
    """What happened at each stage, then the final list."""
    if 1 in results:
        section(s, "Stage 1 · Triage")
        marks = {"accepted": s.green("✓ accepted"), "rejected": s.red("✗ rejected"), "review": s.yellow("? review  ")}
        for r in results[1]:
            note = "" if r["decision"] == "accepted" else s.dim(f"  ({r['reason']})")
            print(f"  {marks[r['decision']]}  {short(r['report'], 64)}{note}")

    if 2 in results:
        section(s, "Stage 2 · Bugs")
        for b in sorted(results[2]["bugs"], key=lambda b: -b["report_count"]):
            flag = s.yellow("  (check: maybe a duplicate)") if b.get("needs_review") else ""
            where = s.dim(f" ({b['location']})") if b.get("location") else ""
            print(f"  {b['bug_id']}  {short(b['title'], 50)}{where}  {s.bold(b['report_count'])} "
                  f"report{'s' if b['report_count'] != 1 else ''}{flag}")

    if 5 in results:
        data = results[5]
        causes = data["root_causes"]
        shared = sum(c["bug_count"] >= 2 for c in causes)
        section(s, f"Final list · {len(causes)} root causes by urgency ({shared} shared by 2+ bugs)")

        def bug_line(b):
            severity = s.level(b["severity"], NAMES[b["severity"]].ljust(9))
            reports = s.dim(f"{b['report_count']} rep.")
            print(f"       {b['urgency']:>5.1f}  {severity}  {b['bug_id']}  {short(b['title'], 44)}  {reports}")

        if not causes:
            print(s.dim("  No root causes yet."))
        for i, c in enumerate(causes, 1):
            badge = s.level(c["urgency_level"], f"[{NAMES[c['urgency_level']]} {c['urgency']:.1f}]")
            alone = s.dim("  (only one bug so far)") if c["bug_count"] == 1 else ""
            print(f"\n  {s.bold(str(i) + '.')} {badge} {s.bold(c['name'])}  {s.dim(c['rc_id'])}{alone}")
            print(f"     severity {s.level(c['severity'])} · {c['bug_count']} bug{'s' if c['bug_count'] != 1 else ''}"
                  f" · {c['report_count']} report{'s' if c['report_count'] != 1 else ''} · confidence {c['confidence']}")
            for b in c["bugs"]:
                bug_line(b)

        if data["unknown"]:
            print(f"\n  {s.bold('?.')} {s.bold('Unknown root cause')}  "
                  f"{s.dim('(the reports say too little to link these bugs)')}")
            for b in data["unknown"]:
                bug_line(b)


def main():
    parser = argparse.ArgumentParser(description="Run report.txt through all five Bugroup stages")
    parser.add_argument("--file", default=REPORT_FILE, help="Reports, one per line (default: report.txt)")
    parser.add_argument("--game", help="The game Stage 3 was trained for (needed if several are trained)")
    parser.add_argument("--backend", choices=["ollama", "claude", "openai"], default=None,
                        help="The LLM for stages 1-3 (default: each stage's config.py)")
    parser.add_argument("--keep", action="store_true",
                        help="Add to the existing bugs and root causes instead of starting fresh")
    parser.add_argument("--verbose", action="store_true", help="Show everything each stage prints")
    parser.add_argument("--setup", action="store_true", help="Train the quick models that are missing, then stop")
    parser.add_argument("--check", action="store_true", help="Only check that everything is ready")
    parser.add_argument("--ui", action="store_true", help="Open the browser interface instead")
    parser.add_argument("--no-color", action="store_true", help="Plain text output")
    for n in (1, 2, 4):
        parser.add_argument(f"--stage{n}", default=None, metavar="MODEL",
                            help=f"Stage {n} model: a folder name in Stage{n}/saved_models/ (default: the best trained)")
    args = parser.parse_args()
    for n in (1, 2, 4):
        name = getattr(args, f"stage{n}")
        if name:
            folder = Path(name) if Path(name).is_absolute() else stage_dir(n) / "saved_models" / name
            if not (folder / "bugroup_meta.json").exists():
                sys.exit(f"--stage{n}: no trained model in {folder}")
            CHOSEN[n] = folder

    if args.ui:
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(PROJECT_DIR / "pipeline_ui.py")]))

    if os.name == "nt":
        os.system("")   # turns on colors in the Windows terminal
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    s = Style(color=not args.no_color and sys.stdout.isatty())
    options = {"file": Path(args.file).resolve(), "game": args.game, "backend": args.backend, "keep": args.keep}

    print(s.bold(s.cyan("\n  BUGROUP")) + s.dim("  ·  player reports → prioritized root causes"))
    if args.setup:
        section(s, "Setup")
        setup_quick_models(lambda t: print("  " + t))
        return

    # ---- 1. Is everything ready?
    section(s, "Checks")
    checks = check_setup(options)
    for c in checks:
        print(f"  {s.green('✓') if c['ok'] else s.red('✗')} {c['what']}"
              + ("" if c["ok"] else f"\n      {s.dim('→ ' + c['fix'])}"))
    if not all(c["ok"] for c in checks):
        print(s.red("\n  Not ready: fix the ✗ items above, then run again."))
        sys.exit(1)
    if args.check:
        print(s.green("\n  Ready."))
        return

    # ---- 2. Run the five stages
    section(s, f"Running {Path(options['file']).name}" + (" (adding to existing results)" if args.keep else ""))
    for stage in STAGES:
        n = stage["n"]
        label = f"  [{n}/5] {stage['name']:<12}"
        live = sys.stdout.isatty() and not args.verbose   # rewrite the same line when finished
        print(label + s.dim(f"{stage['what']} …"), end="\r" if live else "\n", flush=True)
        start = time.time()
        ok, output = run_stage(n, options, on_line=(lambda l: print(s.dim("        │ " + l))) if args.verbose else None)
        seconds = time.time() - start
        if not ok:
            print(label + s.red("✗ failed") + ("\033[K" if live else ""))
            print(s.dim("\n".join("        │ " + l for l in output.strip().splitlines()[-25:])))
            print(s.red(f"\n  Stage {n} failed. The lines above are its output; run it by hand in "
                        f"Stage{n}/ for details."))
            sys.exit(1)
        print(label + s.green("✓ ") + stage_summary(n, load_results()) + s.dim(f"   ({seconds:.0f}s)")
              + ("\033[K" if live else ""))

    # ---- 3. What came out
    print_details(s, load_results())
    section(s, "Saved")
    for n in range(1, 6):
        print(f"  Stage {n}: {s.dim(str(results_file(n).relative_to(PROJECT_DIR)))}")
    print(f"  Readable final list: {s.bold(str(results_file(5).with_suffix('.md').relative_to(PROJECT_DIR)))}\n")


if __name__ == "__main__":
    main()
