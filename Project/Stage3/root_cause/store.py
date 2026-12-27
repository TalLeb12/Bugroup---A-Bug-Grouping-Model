"""
The root-cause store: the game's catalog of root causes with the bugs put under each,
and the bugs left Unknown. Saved to / loaded from one JSON file, which is also the
Stage 3 output (ranked: most bugs first). The output format is the same as before,
so Stages 4 and 5 read it unchanged.
"""
import json
from pathlib import Path

import config

LEVEL = {name: i for i, name in enumerate(config.CONFIDENCE_LEVELS)}   # low 0, medium 1, high 2
CATALOG_FIELDS = ["rc_id", "name", "system", "description", "affected_areas", "typical_symptoms", "example_bugs"]


def cause_text(cause: dict) -> str:
    """What gets embedded for a root cause (for the shortlist and the nearest-cause baseline)."""
    parts = [cause["name"], cause["system"], cause["description"],
             " ".join(cause.get("affected_areas", [])), " ".join(cause.get("typical_symptoms", [])),
             " ".join(cause.get("example_bugs", []))]
    return ". ".join(p for p in parts if p)


class RootCauseStore:
    def __init__(self, catalog=()):
        self.causes: dict[str, dict] = {}    # rc_id -> root cause, with "links": {bug_id: link}
        self.bugs: dict[str, dict] = {}      # bug_id -> latest info from Stage 2 + "status"
        for cause in catalog:
            self.causes[cause["rc_id"]] = {**{k: cause.get(k, []) for k in CATALOG_FIELDS}, "links": {}}

    # ------------------------------------------------------------ changes
    def set_bug(self, bug: dict, status: str, reason: str = ""):
        """Remember a bug (title, place, report count) and what happened to it."""
        self.bugs[bug["bug_id"]] = {
            "bug_id": bug["bug_id"], "title": bug["title"], "location": bug.get("location"),
            "report_count": bug.get("report_count", len(bug.get("reports", []))),
            "status": status, "reason": reason}

    def link(self, rc_id: str, bug_id: str, match: dict, why: str):
        self.causes[rc_id]["links"][bug_id] = {"confidence": match["confidence"], "evidence": match["evidence"],
                                               "hypothesis": self.causes[rc_id]["name"], "why_linked": why}

    # ------------------------------------------------------------ reading
    def catalog(self) -> list[dict]:
        return [{k: c[k] for k in CATALOG_FIELDS} for c in self.causes.values()]

    def causes_of(self, bug_id: str) -> set:
        return {rc_id for rc_id, cause in self.causes.items() if bug_id in cause["links"]}

    def ranked(self) -> list[dict]:
        """Root causes that have bugs, with their bugs and counts, most bugs (then most reports) first."""
        out = []
        for cause in self.causes.values():
            bugs = sorted(({**self.bugs[b], **link}
                           for b, link in cause["links"].items() if b in self.bugs),
                          key=lambda b: (-b["report_count"], b["bug_id"]))
            if not bugs:
                continue
            levels = [LEVEL[b["confidence"]] for b in bugs]
            out.append({
                "rc_id": cause["rc_id"], "name": cause["name"], "system": cause["system"],
                "description": cause["description"],
                "confidence": config.CONFIDENCE_LEVELS[round(sum(levels) / len(levels))],
                "bug_count": len(bugs), "report_count": sum(b["report_count"] for b in bugs),
                "bugs": [{k: b[k] for k in ["bug_id", "title", "location", "report_count", "confidence",
                                            "hypothesis", "evidence", "why_linked"]} for b in bugs],
            })
        return sorted(out, key=lambda c: (-c["bug_count"], -c["report_count"], c["rc_id"]))

    def unused(self) -> list[dict]:
        """Root causes of the catalog that no bug has been put under yet."""
        return [c for c in self.causes.values() if not c["links"]]

    def unknown(self) -> list[dict]:
        return [b for b in self.bugs.values() if b["status"] == "unknown"]

    # ------------------------------------------------------------ save / load
    def save(self, path, extra=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {**(extra or {}), "root_causes": self.ranked(), "unknown": self.unknown(),
                "bugs": list(self.bugs.values()), "catalog": self.catalog()}
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path, catalog):
        """The saved store, on today's catalog. Returns (store, extra)."""
        store = cls(catalog)
        if not Path(path).exists():
            return store, {}
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store.bugs = {b["bug_id"]: b for b in data["bugs"]}
        for cause in data["root_causes"]:
            if cause["rc_id"] not in store.causes:
                raise SystemExit(f"{path} has root cause {cause['rc_id']} ({cause['name']}), which is not in the "
                                 f"trained catalog. Run again with --fresh.")
            store.causes[cause["rc_id"]]["links"] = {
                b["bug_id"]: {k: b[k] for k in ["confidence", "hypothesis", "evidence", "why_linked"]}
                for b in cause["bugs"]}
        extra = {k: v for k, v in data.items() if k not in ("root_causes", "unknown", "bugs", "catalog")}
        return store, extra
