"""
Build the end-to-end test set: 200 Minecraft player reports with the right answer for every stage.

    cd test_dataset
    python collect_test_data.py          (once, needs internet)
    python build_test_set.py             (writes the root causes with an LLM; --no-llm to skip)

What is in it
    120 valid bug reports   about 25 bugs with 2 to 4 reports each (a bug and its Mojira duplicates:
                            Stage 2 should merge them), the rest one report per bug
     40 spam                feedback.minecraft.net suggestions and opinions (never bug reports; Mojira
                            Invalid / Works As Intended tickets are written as bug reports, so not used)
     40 missing info        30 Mojira Incomplete, 10 titles only of real bugs

Root causes. Mojira's moderators link different bugs as "relates to". A group of 4 or more such
bugs in the same category is treated as one root cause. Two bugs of each group (never in the test)
describe the root cause in root_causes_catalog.json; the others are test bugs, and the test checks
that Stage 3 puts them under the same root cause. A few groups only go into the catalog, so the
pipeline also has wrong root causes to choose from.

Files written here
    test_reports.csv          the 200 reports, shuffled: report_id, text, and the right answers
                              (label, bug, root_cause)
    truth_bugs.csv            every test bug: Mojang Priority -> severity, votes, the true urgency rank
    root_cause_pairs.csv      pairs of test bugs: connected (same root cause) or not
    root_causes_catalog.json  the root causes Stage 3 classifies into (stage3 --catalog)
    TEST_SET.md               what is in it, counted

The test set never uses a ticket Stage 1 can train on; Stage 1's build_minecraft_dataset.py in turn
never uses a report that is in this test set.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
PROJECT = HERE.parent
STAGE1_DATA = PROJECT / "Stage1" / "data" / "minecraft"

SEED = 42
N_VALID, N_SPAM, N_MISSING = 120, 40, 40
N_MERGE_BUGS = 25            # bugs that come with 2 to 4 reports
MAX_REPORTS_PER_BUG = 4
N_ROOT_CAUSES = 10           # root causes with test bugs
N_DISTRACTORS = 5            # root causes only in the catalog
MIN_GROUP, MAX_GROUP = 4, 8  # bugs per linked group
CATALOG_BUGS_PER_CAUSE = 2   # bugs that describe a root cause (never in the test)
MIN_CHARS, MAX_CHARS = 25, 1000

# Mojang Priority -> Stage 4's severity levels
PRIORITY_TO_SEVERITY = {"Very Important": "very_high", "Important": "high", "Normal": "medium", "Low": "low"}
SEVERITY_SCORE = {"low": 1, "medium": 2, "high": 3, "very_high": 4}
CONFIRMED = {"Confirmed", "Community Consensus"}


# ---------------------------------------------------------------- text
URL = re.compile(r"https?://\S+|www\.\S+")


def clean(text: str) -> str:
    """One line (Stage 1 reads one report per line), no links, at most MAX_CHARS."""
    text = URL.sub("", str(text or ""))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " | ", text.strip())
    text = re.sub(r"(\s*\|\s*)+", " | ", text).strip(" |")
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS].rsplit(" ", 1)[0] + " ..."
    return text


# A feedback post is only used as spam if it reads as an idea or opinion: English (like the rest of the data)
# and no bug words. Some posts on the suggestion site are really bug reports, and those must not be spam.
BUG_WORDS = re.compile(
    r"\b(bugs?|buggy|glitch\w*|crash\w*|lag\w*|stutter\w*|freez\w*|broken|breaks?|fix\w*|issues?|errors?|"
    r"not working|doesn'?t work|does not work|should work|won'?t|can'?t|cannot|unable|spike|latency|fps|desync\w*|"
    r"inconsistent|incorrect\w*|wrong\w*|correctly|missing|disappear\w*|stuck|exploit\w*|mc-\d+|mcpe-\d+)\b", re.I)
ENGLISH_WORDS = re.compile(
    r"\b(the|and|to|of|it|is|in|that|you|for|would|should|with|this|be|can|add|make|like|please|new)\b", re.I)


def reads_as_suggestion(text: str) -> bool:
    return not BUG_WORDS.search(text) and len(ENGLISH_WORDS.findall(text)) >= max(2, len(text.split()) // 12)


def post_id_of(row) -> str:
    """A check-file post's id, read from its link (Excel rounds the long post_id when the file is saved)."""
    found = re.search(r"/posts/(\d+)", str(row.get("url", "")))
    return found.group(1) if found else str(row.get("post_id", "")).strip()


def ticket_text(t: dict) -> str:
    return clean(f"{t['summary']}. {t['description']}" if t.get("description") else t["summary"])


def english(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.9


def usable(text: str, min_chars=MIN_CHARS) -> bool:
    return len(text) >= min_chars and english(text)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------- what Stage 1 trains on
def stage1_ids() -> set:
    ids = set()
    for path in (STAGE1_DATA / "raw").glob("mojira_*.jsonl"):
        ids |= {r["key"] for r in read_jsonl(path)}
    dataset = STAGE1_DATA / "minecraft_reports.csv"
    if dataset.exists():
        with open(dataset, newline="", encoding="utf-8") as f:
            ids |= {row["source_id"] for row in csv.DictReader(f)}
    return ids


# ---------------------------------------------------------------- root-cause groups
def is_bug(t: dict) -> bool:
    return t.get("resolution") == "Fixed" or t.get("confirmation") in CONFIRMED


def linked_groups(tickets: dict) -> list[list[str]]:
    """
    Connected groups of bugs that Mojira links as "relates to", keeping a link only when both bugs
    share a category. Groups of MIN_GROUP or more; big groups are cut to the best-linked bugs.
    """
    graph = defaultdict(set)
    for key, t in tickets.items():
        if not is_bug(t):
            continue
        for link in t["links"]:
            other = tickets.get(link["key"])
            if link["type"] == "Relates" and other and is_bug(other) and set(t["category"]) & set(other["category"]):
                graph[key].add(other["key"])
                graph[other["key"]].add(key)
    seen, groups = set(), []
    for start in sorted(graph):
        if start in seen:
            continue
        group, todo = [], [start]
        while todo:
            key = todo.pop()
            if key in seen:
                continue
            seen.add(key)
            group.append(key)
            todo.extend(graph[key] - seen)
        if len(group) >= MIN_GROUP:
            group.sort(key=lambda k: (-len(graph[k]), k))
            groups.append(group[:MAX_GROUP])
    return sorted(groups, key=lambda g: (-len(g), g[0]))


# ---------------------------------------------------------------- the catalog
def describe_cause(rc_id: str, bugs: list[dict], llm) -> dict:
    """One catalog entry, written from the bugs that describe it."""
    category = Counter(c for b in bugs for c in b["category"]).most_common(1)
    system = category[0][0] if category else "General"
    if llm is None:
        return {"rc_id": rc_id, "name": f"{system}: {bugs[0]['summary']}"[:100], "system": system,
                "description": " / ".join(b["summary"] for b in bugs),
                "affected_areas": [], "typical_symptoms": [b["summary"] for b in bugs],
                "example_bugs": [b["summary"] for b in bugs]}
    entry = llm(bugs, system)
    return {"rc_id": rc_id, "name": entry["name"], "system": entry.get("system") or system,
            "description": entry["description"], "affected_areas": entry.get("affected_areas", []),
            "typical_symptoms": entry.get("typical_symptoms", []), "example_bugs": [b["summary"] for b in bugs]}


def make_llm(backend: str):
    """An LLM that writes a root cause from a few related Mojira bugs (Stage 3's LLM code, cached)."""
    sys.path.insert(0, str(PROJECT / "Stage3"))
    from pydantic import BaseModel, Field
    from root_cause.llm_json import CachedLLM

    class Cause(BaseModel):
        name: str = Field(description="Short name of the underlying fault, e.g. 'Hopper item transfer timing'")
        system: str = Field(description="The game system, e.g. Redstone, Mobs, Rendering, Audio, World generation")
        description: str = Field(description="One or two sentences: what is wrong inside the game")
        affected_areas: list[str] = Field(description="Where in the game it shows up")
        typical_symptoms: list[str] = Field(description="What players see, 2 to 4 short phrases")

    (HERE / "cache").mkdir(exist_ok=True)
    llm = CachedLLM(backend, cache_file=HERE / "cache" / "catalog_llm_cache.jsonl")
    system_prompt = ("You are a Minecraft: Java Edition developer. You get a few bug reports that Mojang linked as "
                     "related. Describe the ONE underlying fault they share, as a root cause the team would track. "
                     "Be specific to these bugs, not generic. Answer with JSON only, matching this schema:\n"
                     + json.dumps(Cause.model_json_schema(), indent=2))

    def write(bugs, system_hint):
        text = "\n\n".join(f"Bug {b['key']} ({', '.join(b['category'])}): {ticket_text(b)[:600]}" for b in bugs)
        return llm.ask(system_prompt, [{"role": "user", "content": text}], Cause).model_dump()
    return write


# ---------------------------------------------------------------- building
def main():
    parser = argparse.ArgumentParser(description="Build the end-to-end test set")
    parser.add_argument("--backend", default=None, help="LLM for writing the root causes (default: Stage 3's config)")
    parser.add_argument("--no-llm", action="store_true", help="Write the root causes from the bug titles, no LLM")
    args = parser.parse_args()
    rng = random.Random(SEED)

    tickets = {t["key"]: t for t in read_jsonl(RAW / "tickets.jsonl")}
    duplicates = read_jsonl(RAW / "duplicates.jsonl")
    if not tickets or not duplicates:
        raise SystemExit("No data yet. Run: python collect_test_data.py")
    excluded = stage1_ids()
    used = set()                                   # every ticket or post used anywhere in the test set

    def dup_target(row):
        for link in row["links"]:
            if link["type"] == "Duplicate" and (link["label"] or "").lower().startswith("duplicates"):
                return link["key"]
        return next((l["key"] for l in row["links"] if l["type"] == "Duplicate"), None)

    dups_of = defaultdict(list)
    for row in duplicates:
        target = dup_target(row)
        if target and row["key"] not in excluded and usable(ticket_text(row)):
            dups_of[target].append(row)

    # ---- 1. root causes from linked groups
    groups = [g for g in linked_groups(tickets) if not set(g) & excluded]
    rng.shuffle(groups)
    with_test = groups[:N_ROOT_CAUSES]
    only_catalog = groups[N_ROOT_CAUSES:N_ROOT_CAUSES + N_DISTRACTORS]
    if len(with_test) < N_ROOT_CAUSES:
        print(f"note: only {len(with_test)} linked groups of {MIN_GROUP}+ bugs found (wanted {N_ROOT_CAUSES}). "
              f"Download more: python collect_test_data.py --duplicates 5000")
    llm = None if args.no_llm else make_llm(args.backend or _stage3_backend())
    catalog, root_cause_of, rc_test_bugs = [], {}, defaultdict(list)
    for n, group in enumerate(with_test + only_catalog, 1):
        rc_id = f"MC-RC{n:02d}"
        describe = [tickets[k] for k in group[:CATALOG_BUGS_PER_CAUSE]]
        print(f"  writing {rc_id} from {', '.join(b['key'] for b in describe)}")
        catalog.append(describe_cause(rc_id, describe, llm))
        used |= {b["key"] for b in describe}
        if group in with_test:
            for key in group[CATALOG_BUGS_PER_CAUSE:]:
                if usable(ticket_text(tickets[key])):
                    root_cause_of[key] = rc_id
                    rc_test_bugs[rc_id].append(key)

    # ---- 2. the test bugs and their reports
    def candidate(key):
        t = tickets.get(key)
        return t and is_bug(t) and key not in excluded and key not in used and usable(ticket_text(t))

    reports, bugs = [], {}

    def add_bug(key, extra_reports):
        t = tickets[key]
        texts = [(ticket_text(t), key)] + [(ticket_text(d), d["key"]) for d in extra_reports]
        seen_texts = set()
        for text, source_id in texts:
            norm = re.sub(r"\W+", " ", text.lower()).strip()
            if norm in seen_texts:
                continue
            seen_texts.add(norm)
            reports.append({"text": text, "label": "valid_bug", "bug": key, "root_cause": root_cause_of.get(key, ""),
                            "source": "mojira_bug" if source_id == key else "mojira_duplicate", "source_id": source_id})
            used.add(source_id)
        bugs[key] = t

    # root-cause test bugs first (with their duplicates, if any)
    for keys in rc_test_bugs.values():
        for key in keys:
            if candidate(key):
                add_bug(key, dups_of.get(key, [])[:MAX_REPORTS_PER_BUG - 1])
    # bugs with duplicates (Stage 2 must merge them)
    merge_keys = [k for k in sorted(dups_of, key=lambda k: (-len(dups_of[k]), k)) if candidate(k)]
    rng.shuffle(merge_keys)
    for key in merge_keys:
        if sum(1 for b in bugs if any(r["bug"] == b and r["source"] == "mojira_duplicate" for r in reports)) >= N_MERGE_BUGS:
            break
        if sum(r["label"] == "valid_bug" for r in reports) + 2 > N_VALID:
            break
        room = min(MAX_REPORTS_PER_BUG - 1, N_VALID - sum(r["label"] == "valid_bug" for r in reports) - 1)
        add_bug(key, dups_of[key][:room])
    # single bugs until 120 valid reports (bugs with a Mojang Priority first: they count for Stage 4 and 5)
    singles = [k for k in tickets if candidate(k)]
    rng.shuffle(singles)
    singles.sort(key=lambda k: tickets[k]["mojang_priority"] is None)
    for key in singles:
        if sum(r["label"] == "valid_bug" for r in reports) >= N_VALID:
            break
        add_bug(key, [])

    # ---- 3. spam and missing info
    def take(rows, n, label, source, text_of=ticket_text, min_chars=MIN_CHARS):
        rows = [r for r in rows if r["key"] not in excluded and r["key"] not in used and usable(text_of(r), min_chars)]
        rng.shuffle(rows)
        for r in rows[:n]:
            reports.append({"text": text_of(r), "label": label, "bug": "", "root_cause": "",
                            "source": source, "source_id": r["key"]})
            used.add(r["key"])
        return min(n, len(rows))

    listed = set()                     # posts in Stage 1's check file might be complaints: never spam
    check_file = STAGE1_DATA / "feedback_complaints_to_check.csv"
    if check_file.exists():
        with open(check_file, newline="", encoding="utf-8-sig") as f:
            listed = {f"feedback-{post_id_of(row)}" for row in csv.DictReader(f)}
    feedback = [{"key": f"feedback-{p['id']}", **p} for p in read_jsonl(STAGE1_DATA / "raw" / "feedback_posts.jsonl")
                if not p.get("complaint_candidate") and f"feedback-{p['id']}" not in listed
                and reads_as_suggestion(f"{p['title']}. {p['details']}")]
    take(feedback, N_SPAM, "spam", "feedback_suggestion",
         text_of=lambda p: clean(f"{p['title']}. {p['details']}" if p["details"] else p["title"]))
    got_m = take(read_jsonl(RAW / "incomplete.jsonl"), N_MISSING - N_MISSING // 4, "missing_info", "mojira_incomplete")
    title_pool = [{"key": f"{k}-title", "summary": t["summary"]} for k, t in tickets.items()
                  if is_bug(t) and k not in used and k not in excluded]
    take(title_pool, N_MISSING - got_m, "missing_info", "mojira_title_only",
         text_of=lambda r: clean(r["summary"]), min_chars=15)

    # ---- 4. write everything
    rng.shuffle(reports)
    for n, r in enumerate(reports, 1):
        r["report_id"] = f"R{n:03d}"
    write_csv(HERE / "test_reports.csv", reports, ["report_id", "text", "label", "bug", "root_cause", "source", "source_id"])

    counts = Counter(r["bug"] for r in reports if r["bug"])
    truth_bugs = []
    ranked = sorted(bugs.values(), key=lambda t: (-SEVERITY_SCORE.get(PRIORITY_TO_SEVERITY.get(t["mojang_priority"]), 0),
                                                 -(t["votes"] or 0), t["key"]))
    for rank, t in enumerate(ranked, 1):
        severity = PRIORITY_TO_SEVERITY.get(t["mojang_priority"], "")
        truth_bugs.append({"bug": t["key"], "title": t["summary"], "reports_in_test": counts[t["key"]],
                           "mojira_duplicates": len(dups_of.get(t["key"], [])), "mojang_priority": t["mojang_priority"] or "",
                           "severity": severity, "votes": t["votes"] or 0, "category": "; ".join(t["category"]),
                           "root_cause": root_cause_of.get(t["key"], ""), "urgency_rank": rank if severity else ""})
    write_csv(HERE / "truth_bugs.csv", truth_bugs, list(truth_bugs[0]))

    pairs = connected_and_unrelated_pairs(bugs, root_cause_of, rng)
    write_csv(HERE / "root_cause_pairs.csv", pairs, ["bug_a", "bug_b", "connected", "root_cause"])
    (HERE / "root_causes_catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    write_card(reports, truth_bugs, pairs, catalog)

    print(f"\n{len(reports)} reports saved to {HERE / 'test_reports.csv'}")
    print(f"  {Counter(r['label'] for r in reports)}")
    print(f"  {len(bugs)} bugs ({sum(c >= 2 for c in counts.values())} with 2+ reports), "
          f"{sum(1 for b in truth_bugs if b['severity'])} with a Mojang Priority")
    print(f"  {len(catalog)} root causes in the catalog, {sum(p['connected'] == '1' for p in pairs)} connected pairs, "
          f"{sum(p['connected'] == '0' for p in pairs)} unrelated pairs")
    print("Next (from the project folder): python evaluate_all.py")


def _stage3_backend():
    text = (PROJECT / "Stage3" / "config.py").read_text(encoding="utf-8")
    match = re.search(r'^LLM_BACKEND\s*=\s*"(\w+)"', text, re.M)
    return match.group(1) if match else "ollama"


def connected_and_unrelated_pairs(bugs, root_cause_of, rng):
    """Every pair of test bugs with the same root cause, and as many clearly unrelated pairs."""
    connected = [{"bug_a": a, "bug_b": b, "connected": "1", "root_cause": root_cause_of[a]}
                 for a, b in combinations(sorted(root_cause_of), 2) if a in bugs and b in bugs
                 and root_cause_of[a] == root_cause_of[b]]
    linked = {(a, l["key"]) for a, t in bugs.items() for l in t["links"]}
    unrelated, keys = [], sorted(bugs)
    tries = 0
    while len(unrelated) < max(len(connected), 20) and tries < 20000:
        tries += 1
        a, b = sorted(rng.sample(keys, 2))
        ta, tb = bugs[a], bugs[b]
        if (a, b) in linked or (b, a) in linked or set(ta["category"]) & set(tb["category"]) or not ta["category"] \
                or not tb["category"] or (root_cause_of.get(a) and root_cause_of.get(a) == root_cause_of.get(b)):
            continue
        pair = {"bug_a": a, "bug_b": b, "connected": "0", "root_cause": ""}
        if pair not in unrelated:
            unrelated.append(pair)
    return connected + unrelated


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_card(reports, truth_bugs, pairs, catalog):
    labels = Counter(r["label"] for r in reports)
    sources = Counter((r["label"], r["source"]) for r in reports)
    per_bug = Counter(b["reports_in_test"] for b in truth_bugs)
    fingerprint = hashlib.sha256("".join(r["text"] for r in reports).encode()).hexdigest()[:12]
    lines = ["# End-to-end test set (Minecraft: Java Edition)", "",
             f"{len(reports)} player reports; fingerprint `{fingerprint}` (changes if the reports change).", "",
             "| Label | Reports |", "|---|---|"] + [f"| {k} | {v} |" for k, v in labels.items()] + [
             "", "| Label | Source | Reports |", "|---|---|---|"] + [
             f"| {l} | {s} | {n} |" for (l, s), n in sorted(sources.items())] + [
             "", "## The right answers", "",
             "| Stage | Answer | From |", "|---|---|---|",
             "| 1 Triage | label | Mojang's resolution (Fixed or confirmed / Incomplete), "
             "feedback.minecraft.net suggestions (spam), bug titles only (missing info) |",
             "| 2 Merging | bug | a Mojira bug and its tickets resolved Duplicate |",
             "| 3 Root causes | root_cause_pairs.csv | groups of bugs Mojang links as 'relates to' in one category |",
             "| 4 Severity | truth_bugs.csv severity | Mojang Priority: Very Important = very_high, Important = high, "
             "Normal = medium, Low = low |",
             "| 5 Urgency | truth_bugs.csv urgency_rank | Mojang Priority, then votes |", "",
             f"Bugs by number of reports in the test: {dict(sorted(per_bug.items()))}.  ",
             f"{sum(1 for b in truth_bugs if b['severity'])} of {len(truth_bugs)} bugs have a Mojang Priority "
             "(only those count for Stages 4 and 5).  ",
             f"{len(catalog)} root causes in the catalog; {sum(p['connected'] == '1' for p in pairs)} connected pairs, "
             f"{sum(p['connected'] == '0' for p in pairs)} unrelated pairs (different category, no link).", "",
             "## Keep in mind", "",
             "- 'Relates to' groups stand in for root causes: Mojang linked them as connected, which usually but not "
             "always means one fault. Read root_causes_catalog.json and drop a cause that looks like a grab bag.",
             "- Mojang Priority is set only on some confirmed bugs, so Stages 4 and 5 are scored on that part.",
             "- Mojira tickets are written for a bug tracker; real in-game feedback is messier.", ""]
    (HERE / "TEST_SET.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
