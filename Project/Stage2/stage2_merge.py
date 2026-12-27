"""
Stage 2 - Merging identical bugs. Connects Stage 2A (embedder) and Stage 2B (LLM matcher).

Reads the accepted reports from Stage 1 (it finds Stage 1's output on its own) and
merges reports that say exactly the same thing into one bug with a report count.

Every report gets one of two actions:
    merged    -> the same bug as an existing one: that bug's count goes up
    new_bug   -> no match, so it starts a new bug
                 (flagged for review if the LLM was unsure about a candidate)

Flow:
    accepted report --> [2A embedder] vector --> k nearest bugs (cosine)
                              |
                              v  for each candidate, most similar first
                        [2B LLM] same? --same------> merged into that bug
                              |      --unsure-----> remembered, try the next one
                              |      --different--> try the next one
                              v  no candidate left
                           new_bug  (needs_review if any answer was "unsure")

The bug store (results/bugs.json) keeps growing: run this again after Stage 1
processes new reports, and they are checked against the bugs already there.

Run from the project folder:
    python stage2_merge.py                                     (finds Stage 1's newest results)
    python stage2_merge.py --input ../Stage1/results/triage_results.json
    python stage2_merge.py --embedder saved_models/transformer --backend claude
    python stage2_merge.py --method cosine                     (baseline, no LLM)
    python stage2_merge.py --fresh                             (forget the old bugs, start over)
"""
import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import config
from stage2a_embedder import load_embedder
from stage2a_embedder.index import BugIndex
from stage2a_embedder.text import report_to_text
from stage2b_matcher import MatchDecision, Matcher, MatcherError

METHODS = ["cosine", "llm", "llm_abstain"]


# ====================================================================== Stage 1 input
def _is_triage_output(path: Path) -> bool:
    """True if the file is a list of results written by stage1_triage.py."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return False
    return isinstance(data, list) and bool(data) and all(
        isinstance(r, dict) and {"report", "decision"} <= set(r) for r in data)


def find_stage1_results() -> Path:
    """
    Find Stage 1's output without being told where it is: every `results/*.json`
    written by stage1_triage.py in the folders next to this project (Stage1/ first
    of all), and take the newest.
    """
    candidates = [config.STAGE1_RESULTS] if config.STAGE1_RESULTS.exists() else []
    for path in config.PROJECT_DIR.parent.glob("*/results/*.json"):
        if path.resolve().parent.parent != config.PROJECT_DIR.resolve():   # skip our own results
            candidates.append(path)
    candidates = [p for p in set(candidates) if _is_triage_output(p)]
    if not candidates:
        raise FileNotFoundError(
            f"No Stage 1 results found. Expected {config.STAGE1_RESULTS}\n"
            f"Run Stage 1 first (python stage1_triage.py --file reports.txt), or pass --input.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def load_stage1_results(path) -> tuple[list[dict], dict]:
    """The accepted reports (with their structured form), and how many of each decision were skipped."""
    results = json.loads(Path(path).read_text(encoding="utf-8"))
    accepted = [{"report": r["report"], "structured": r["structured"]}
                for r in results if r["decision"] == "accepted" and r.get("structured")]
    skipped = {}
    for r in results:
        if r["decision"] != "accepted":
            skipped[r["decision"]] = skipped.get(r["decision"], 0) + 1
    return accepted, skipped


def file_hash(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ====================================================================== The bug store
class BugStore:
    """Every bug with its reports. Saved to / loaded from one JSON file."""

    def __init__(self):
        self.bugs: dict[str, dict] = {}
        self.processed_inputs: list[dict] = []

    def new_bug(self, item: dict) -> str:
        bug_id = f"BUG-{len(self.bugs) + 1:04d}"
        self.bugs[bug_id] = {
            "bug_id": bug_id,
            "title": item["structured"].get("what_happened"),   # from the first report
            "location": item["structured"].get("location"),
            "report_count": 0,
            "needs_review": False,
            "possible_duplicate_of": [],   # bugs the LLM was unsure about
            "reports": [],
        }
        return bug_id

    def add_report(self, bug_id: str, item: dict, merge_info: dict):
        bug = self.bugs[bug_id]
        bug["reports"].append({**item, "merge": merge_info})
        bug["report_count"] = len(bug["reports"])

    def all_reports(self):
        """(bug_id, item) for every stored report."""
        for bug_id, bug in self.bugs.items():
            for item in bug["reports"]:
                yield bug_id, item

    def already_processed(self, sha256: str) -> bool:
        return any(p["sha256"] == sha256 for p in self.processed_inputs)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"processed_inputs": self.processed_inputs, "bugs": list(self.bugs.values())}
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        store = cls()
        if Path(path).exists():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            store.processed_inputs = data["processed_inputs"]
            store.bugs = {bug["bug_id"]: bug for bug in data["bugs"]}
        return store


# ====================================================================== Merging
@dataclass
class MergeResult:
    report: str
    action: str                   # "merged" | "new_bug"
    bug_id: str                   # the bug the report now belongs to
    reason: str                   # why, in plain words
    similarity: Optional[float]   # cosine similarity to the closest existing bug
    needs_review: bool = False    # the LLM was unsure about some candidate
    candidates: list = field(default_factory=list)   # what was checked, for reading later


class Merger:
    def __init__(self, embedder, matcher=None, method=config.MERGE_METHOD, store=None,
                 k=config.CANDIDATE_K, min_similarity=config.CANDIDATE_MIN_SIMILARITY):
        # The minimum similarity comes from config.py if set there, otherwise from training.
        if min_similarity is None:
            min_similarity = embedder.candidate_min_similarity or 0.0
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}. Choose from {METHODS}")
        if method == "cosine" and embedder.cosine_threshold is None:
            raise ValueError("this embedder has no cosine threshold; train it with stage2a_embedder.train")
        if method != "cosine" and matcher is None:
            raise ValueError(f"method {method!r} needs a matcher (LLM)")
        self.embedder, self.matcher, self.method = embedder, matcher, method
        self.k, self.min_similarity = k, min_similarity
        self.store = store or BugStore()
        self.llm_calls = 0

        # Put the reports already in the store into the vector index.
        self.index = BugIndex()
        stored = list(self.store.all_reports())
        if stored:
            vectors = self.embedder.encode([report_to_text(item["structured"]) for _, item in stored])
            for (bug_id, _), vector in zip(stored, vectors):
                self.index.add(vector, bug_id)

    def process(self, item: dict) -> MergeResult:
        """item: {"report": "free text", "structured": {Stage 1B JSON}}"""
        # ---- Stage 2A: vector + the k nearest bugs
        vector = self.embedder.encode([report_to_text(item["structured"])])[0]
        candidates = self.index.search(vector, self.k)
        best_similarity = round(candidates[0][1], 3) if candidates else None

        def result(action, bug_id, reason, needs_review=False, checked=()):
            return MergeResult(item["report"], action, bug_id, reason, best_similarity, needs_review, list(checked))

        # ---- Stage 2B: decide
        if self.method == "cosine":
            outcome = self._decide_by_cosine(candidates)
        else:
            outcome = self._decide_by_llm(item, candidates)
        action, target, reason, needs_review, checked = outcome

        # ---- update the store and the index
        if action == "new_bug":
            target = self.store.new_bug(item)
            if needs_review:
                bug = self.store.bugs[target]
                bug["needs_review"] = True
                bug["possible_duplicate_of"] = [c["bug_id"] for c in checked if c.get("decision") == "unsure"]
        self.store.add_report(target, item, {"action": action, "reason": reason, "similarity": best_similarity})
        self.index.add(vector, target)
        return result(action, target, reason, needs_review, checked)

    def _decide_by_cosine(self, candidates):
        """Baseline: merge into the nearest bug if it is similar enough."""
        threshold = self.embedder.cosine_threshold
        if candidates and candidates[0][1] >= threshold:
            bug_id, similarity = candidates[0]
            return "merged", bug_id, f"cosine {similarity:.2f} >= {threshold:.2f}", False, []
        return "new_bug", None, "no bug similar enough", False, []

    def _decide_by_llm(self, item, candidates):
        """Ask the LLM about each candidate, most similar first. Stop at the first 'same'."""
        checked = []
        for bug_id, similarity in candidates:
            if similarity < self.min_similarity:
                break   # sorted, so the rest are even less similar
            bug = self.store.bugs[bug_id]
            try:
                self.llm_calls += 1
                answer = self.matcher.compare(item, bug["reports"][:config.REPORTS_SHOWN_PER_BUG],
                                              bug["report_count"])
            except MatcherError as error:
                answer = MatchDecision(reason=f"LLM failed: {error}", decision="unsure")
            checked.append({"bug_id": bug_id, "similarity": round(similarity, 3),
                            "decision": answer.decision, "reason": answer.reason})
            if answer.decision == "same":
                return "merged", bug_id, answer.reason, False, checked

        unsure = [c["bug_id"] for c in checked if c["decision"] == "unsure"]
        if unsure:
            return "new_bug", None, f"LLM unsure about {', '.join(unsure)}, so not merged", True, checked
        if checked:
            return "new_bug", None, "LLM: different from every candidate", False, checked
        return "new_bug", None, "no candidate similar enough", False, checked

    def process_many(self, items):
        return [self.process(item) for item in items]


# ====================================================================== Command line
def print_bug_table(store: BugStore):
    bugs = sorted(store.bugs.values(), key=lambda b: -b["report_count"])
    print(f"\n{'bug':<10} {'reports':>7}  {'review':<6}  title (location)")
    for bug in bugs:
        location = f" ({bug['location']})" if bug["location"] else ""
        print(f"{bug['bug_id']:<10} {bug['report_count']:>7}  {'yes' if bug['needs_review'] else '':<6}  "
              f"{bug['title']}{location}")


def main():
    parser = argparse.ArgumentParser(description="Run Stage 2: merge identical bug reports")
    parser.add_argument("--input", help="Stage 1 results file (default: found automatically)")
    parser.add_argument("--embedder", default=config.MODELS_DIR / "baseline",
                        help="Folder of a trained embedder")
    parser.add_argument("--method", choices=METHODS, default=config.MERGE_METHOD)
    parser.add_argument("--backend", choices=["ollama", "claude", "openai"], default=config.LLM_BACKEND)
    parser.add_argument("--model", default=None, help="Override the LLM model name from config.py")
    parser.add_argument("--store", default=config.BUG_STORE, help="The bug store (JSON file)")
    parser.add_argument("--fresh", action="store_true", help="Ignore the existing store and start over")
    args = parser.parse_args()

    # 1. Find and read Stage 1's output
    input_file = Path(args.input) if args.input else find_stage1_results()
    print(f"Stage 1 results: {input_file.resolve()}")
    items, skipped = load_stage1_results(input_file)
    print(f"{len(items)} accepted reports to merge"
          + (f" (skipped: {', '.join(f'{n} {d}' for d, n in skipped.items())})" if skipped else ""))

    store = BugStore() if args.fresh else BugStore.load(args.store)
    sha256 = file_hash(input_file)
    if store.already_processed(sha256):
        print(f"\nThis file was already merged into {args.store}. Nothing to do "
              f"(use --fresh to start over).")
        return
    if store.bugs:
        print(f"Continuing the store: {len(store.bugs)} bugs already in {args.store}")
    if not items:
        print("Nothing to merge.")
        return

    # 2. Merge
    matcher = None
    if args.method != "cosine":
        matcher = Matcher(backend=args.backend, model=args.model, allow_unsure=args.method == "llm_abstain")
    merger = Merger(load_embedder(args.embedder), matcher, args.method, store)
    results = merger.process_many(items)

    # 3. Show in the terminal...
    print()
    for r in results:
        mark = "  <- review" if r.needs_review else ""
        print(f"{r.action:<8} {r.bug_id}  {r.report[:70]!r}{mark}\n         {r.reason}")
    print_bug_table(store)

    # ...and save: the store (input for Stage 3) and this run's decisions.
    store.processed_inputs.append({"file": str(input_file.resolve()), "sha256": sha256,
                                   "reports": len(items), "method": args.method,
                                   "date": datetime.now().isoformat(timespec="seconds")})
    store.save(args.store)
    run_file = Path(args.store).parent / "merge_run.json"
    run_file.write_text(json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(store.bugs)} bugs saved to {Path(args.store).resolve()}"
          f"\nThis run's decisions saved to {run_file.resolve()}"
          + (f"\nLLM calls: {merger.llm_calls}" if matcher else ""))


if __name__ == "__main__":
    main()
