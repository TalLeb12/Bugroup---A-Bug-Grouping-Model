"""
Stage 3 as a classifier, for one bug at a time:

    catalog of root causes (from training: the game's known root causes)
                 │
    bug ──► [embedding] shortlist: the closest root causes (only if the catalog is long)
                 │
                 ▼
            [LLM] which root causes in the list does this bug come from?
                 │  confidence below MIN_CONFIDENCE? dropped
                 ▼
            0 left ──► Unknown        1 or 2 left ──► the bug is put under them

The LLM never invents a root cause: an id that is not in the catalog is dropped.
A bug can end up under up to MAX_CAUSES_PER_BUG root causes.
"""
from dataclasses import dataclass, field

import numpy as np

import config
from .llm_json import LLMError
from .prompts import classify_messages, classify_system
from .schema import Classification
from .store import LEVEL, RootCauseStore, cause_text


def bug_text(bug: dict) -> str:
    """Title, place, and what each report says happened (for embeddings)."""
    happened = "; ".join((r.get("structured") or {}).get("what_happened") or r.get("report", "")
                         for r in bug["reports"])
    return f"{bug['title']}. Location: {bug.get('location') or 'unknown'}. {happened}"


@dataclass
class ClassifyResult:
    bug_id: str
    title: str
    status: str                                       # "linked" | "unknown"
    reason: str                                       # why, in plain words
    root_causes: list = field(default_factory=list)   # [rc_id, ...]


class Classifier:
    def __init__(self, llm, embedder, catalog, examples=(), min_confidence=config.MIN_CONFIDENCE, store=None):
        if not catalog:
            raise SystemExit("The catalog of root causes is empty: nothing to classify into.")
        self.llm, self.embedder, self.examples = llm, embedder, list(examples)
        self.catalog = list(catalog)
        self.ids = [c["rc_id"] for c in self.catalog]
        self.min_level = LEVEL[min_confidence]
        self.store = store or RootCauseStore(self.catalog)
        self.vectors = np.asarray(self.embedder.encode([cause_text(c) for c in self.catalog]))
        self._full_prompt = classify_system(self.catalog)

    def shortlist(self, bug: dict) -> list[dict]:
        """The whole catalog, or, if it is long, the SHORTLIST_SIZE root causes closest to the bug."""
        if len(self.catalog) <= config.SHORTLIST_SIZE:
            return self.catalog
        similarity = self.vectors @ self.embedder.encode([bug_text(bug)])[0]
        keep = sorted(np.argsort(-similarity)[:config.SHORTLIST_SIZE])
        return [self.catalog[i] for i in keep]

    def classify(self, bug: dict):
        """The LLM's answer, kept to valid ids and confident picks. Returns (matches, reason, all_matches)."""
        shown = self.shortlist(bug)
        system = self._full_prompt if len(shown) == len(self.catalog) else classify_system(shown)
        answer = self.llm.ask(system, classify_messages(bug, self.examples), Classification)
        valid_ids, seen, matches = {c["rc_id"] for c in shown}, set(), []
        for m in answer.matches:
            m = m.model_dump()
            m["rc_id"] = m["rc_id"].strip().strip("[]")
            if m["rc_id"] in valid_ids and m["rc_id"] not in seen:
                seen.add(m["rc_id"])
                matches.append(m)
        confident = [m for m in matches if LEVEL[m["confidence"]] >= self.min_level][:config.MAX_CAUSES_PER_BUG]
        return confident, answer.reason, matches

    def process(self, bug: dict) -> ClassifyResult:
        try:
            confident, reason, matches = self.classify(bug)
        except LLMError as error:
            self.store.set_bug(bug, "unknown", f"LLM failed: {error}")
            return ClassifyResult(bug["bug_id"], bug["title"], "unknown", "LLM failed")
        if not confident:
            why = ("no root cause in the list fits" if not matches
                   else "only low-confidence matches: " + ", ".join(m["rc_id"] for m in matches))
            self.store.set_bug(bug, "unknown", f"{why}. LLM: {reason}")
            return ClassifyResult(bug["bug_id"], bug["title"], "unknown", why)
        self.store.set_bug(bug, "linked", reason)
        for m in confident:
            self.store.link(m["rc_id"], bug["bug_id"], m, f"LLM: {reason}")
        ids = [m["rc_id"] for m in confident]
        return ClassifyResult(bug["bug_id"], bug["title"], "linked", ", ".join(ids), ids)

    def process_many(self, bugs, progress=False):
        results = []
        for n, bug in enumerate(bugs, 1):
            if progress:
                print(f"\r  {n}/{len(bugs)}", end="", flush=True)
            results.append(self.process(bug))
        if progress and bugs:
            print()
        return results
