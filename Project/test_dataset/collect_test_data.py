"""
Download the Mojira tickets for the end-to-end test set. Run on your own computer (needs internet):

    cd test_dataset
    python collect_test_data.py

What it downloads (into test_dataset/raw/), skipping every ticket already in Stage 1's data:

    duplicates.jsonl   tickets resolved Duplicate, each pointing to the bug it duplicates
                       -> Stage 2: reports of the same bug, written by different players
    tickets.jsonl      the bugs they duplicate, plus the bugs those are linked to ("relates to"),
                       with Mojang Priority, votes, category and fix versions
                       -> Stage 3: linked bugs; Stage 4: Mojang Priority; Stage 5: the ranking
    incomplete.jsonl   Incomplete tickets                     -> Stage 1: missing info

It prints, after the first page, how many tickets carry links and a Mojang Priority, so you
can see right away whether the data has what the test needs. Stop it and run it again to
continue; --redo starts over. Takes about 20 to 40 minutes (it waits between requests).
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

API = "https://bugs.mojang.com/api/jql-search-post"
PROJECT = "MC"
HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
STAGE1_RAW = HERE.parent / "Stage1" / "data" / "minecraft" / "raw"

PAGE_SIZE = 50
PAUSE_SECONDS = 1.0

# Mojira's custom fields (as the bugs.mojang.com website reads them)
F_CONFIRMATION, F_CATEGORY, F_PRIORITY, F_VOTES = "customfield_10054", "customfield_10055", "customfield_10049", "customfield_10070"


# ---------------------------------------------------------------- talking to Mojira
def search(jql: str, page: int = 0, size: int = PAGE_SIZE) -> dict:
    body = json.dumps({"advanced": True, "project": PROJECT, "search": jql, "maxResults": size, "page": page}).encode()
    request = urllib.request.Request(API, data=body, method="POST", headers={
        "Content-Type": "application/json", "Accept": "application/json",
        "User-Agent": "Bugroup student project (bug report triage dataset)"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(10 * (attempt + 1))
                continue
            raise SystemExit(f"Mojira answered {error.code} to: {jql}")
        except urllib.error.URLError as error:
            if attempt < 3:
                time.sleep(10)
                continue
            raise SystemExit(f"Could not reach {API}: {error}")
    return {}


def has_next(answer: dict, got: int) -> bool:
    pagination = answer.get("pagination") or {}
    if isinstance(pagination.get("hasNextPage"), bool):
        return pagination["hasNextPage"]
    if isinstance(answer.get("isLast"), bool):
        return not answer["isLast"]
    return got == PAGE_SIZE


def working_query(resolution: str) -> str:
    """Mojira's endpoint rejects some JQL quietly (it just returns nothing): try simpler forms."""
    for jql in (f'resolution = "{resolution}" ORDER BY key DESC', f'resolution = "{resolution}"'):
        if search(jql, 0, 1).get("issues"):
            return jql
        time.sleep(PAUSE_SECONDS)
    raise SystemExit(f"No search for resolution {resolution!r} returned tickets.")


# ---------------------------------------------------------------- reading a ticket
def adf_to_text(node) -> str:
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    kind = node.get("type")
    if kind == "text":
        return node.get("text", "")
    if kind == "hardBreak":
        return "\n"
    if kind in ("codeBlock", "media", "mediaSingle", "mediaGroup", "inlineCard", "emoji", "mention"):
        return ""
    inner = "".join(adf_to_text(child) for child in node.get("content", []))
    return inner.strip() + "\n" if kind in ("paragraph", "heading", "listItem", "blockquote", "tableRow", "panel") else inner


def links_of(fields: dict) -> list[dict]:
    """[{"type": "Duplicate", "direction": "outward"/"inward", "label": "duplicates", "key": "MC-1"}, ...]"""
    out = []
    for link in fields.get("issuelinks") or []:
        kind = link.get("type") or {}
        for direction in ("outward", "inward"):
            other = link.get(f"{direction}Issue")
            if other and other.get("key"):
                out.append({"type": kind.get("name"), "direction": direction,
                            "label": kind.get(direction), "key": other["key"]})
    return out


def value(field):
    return field.get("value") if isinstance(field, dict) else field


def to_row(issue: dict) -> dict:
    f = issue.get("fields") or {}
    category = f.get(F_CATEGORY) or []
    return {
        "key": issue["key"],
        "summary": (f.get("summary") or "").strip(),
        "description": adf_to_text(f.get("description")).strip(),
        "resolution": (f.get("resolution") or {}).get("name"),
        "status": (f.get("status") or {}).get("name"),
        "confirmation": value(f.get(F_CONFIRMATION)),
        "mojang_priority": value(f.get(F_PRIORITY)),
        "category": [value(c) for c in category] if isinstance(category, list) else [value(category)],
        "votes": f.get(F_VOTES) or 0,
        "created": f.get("created"),
        "versions": [v.get("name") for v in f.get("versions") or []],
        "fix_versions": [v.get("name") for v in f.get("fixVersions") or []],
        "links": links_of(f),
    }


# ---------------------------------------------------------------- files
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def stage1_keys() -> set:
    """Every ticket Stage 1 can train on: the test set never uses these."""
    keys = set()
    for path in STAGE1_RAW.glob("mojira_*.jsonl"):
        keys |= {row["key"] for row in read_jsonl(path)}
    return keys


def collect_resolution(resolution: str, path: Path, wanted: int, skip: set, check_fields=False):
    rows = read_jsonl(path)
    have = {r["key"] for r in rows}
    if len(rows) >= wanted:
        print(f"{resolution:<18} {len(rows)} already downloaded")
        return rows
    jql = working_query(resolution)
    page = 0
    with open(path, "a", encoding="utf-8") as out:
        while len(rows) < wanted:
            answer = search(jql, page)
            issues = answer.get("issues") or []
            if not issues:
                break
            for issue in issues:
                key = issue.get("key", "")
                if not key.startswith(PROJECT + "-") or key in have or key in skip:
                    continue
                row = to_row(issue)
                have.add(key)
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if check_fields and page == 0:
                report_fields(rows)
            print(f"\r{resolution:<18} {len(rows)}/{wanted}  (page {page + 1})", end="", flush=True)
            if not has_next(answer, len(issues)):
                break
            page += 1
            time.sleep(PAUSE_SECONDS)
    print(f"\r{resolution:<18} {len(rows)} saved to {path.name}" + " " * 20)
    return rows


def report_fields(rows):
    links = sum(bool(r["links"]) for r in rows)
    print(f"\n  check on the first page: {links}/{len(rows)} tickets have links "
          f"(types: {dict(Counter(l['type'] for r in rows for l in r['links']))})")
    if not links:
        print("  WARNING: no links came back. The test needs them for Stage 2 and 3; send this output to us.")


def fetch_keys(keys: list[str], path: Path, label: str):
    """Download tickets by key (bugs that duplicates point to, and bugs linked to them)."""
    rows = read_jsonl(path)
    have = {r["key"] for r in rows}
    todo = [k for k in dict.fromkeys(keys) if k not in have]
    if not todo:
        return rows
    print(f"{label}: {len(todo)} tickets to download")
    batch_ok = None
    with open(path, "a", encoding="utf-8") as out:
        i = 0
        while i < len(todo):
            batch = todo[i:i + 40] if batch_ok is not False else todo[i:i + 1]
            jql = f"key in ({', '.join(batch)})" if len(batch) > 1 else f"key = {batch[0]}"
            issues = search(jql, 0, len(batch)).get("issues") or []
            if len(batch) > 1 and not issues and batch_ok is None:
                batch_ok = False             # "key in (...)" not accepted: one ticket at a time
                continue
            batch_ok = batch_ok if batch_ok is not None else True
            for issue in issues:
                if issue.get("key") in have:
                    continue
                row = to_row(issue)
                have.add(row["key"])
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            i += len(batch)
            print(f"\r  {min(i, len(todo))}/{len(todo)}", end="", flush=True)
            time.sleep(PAUSE_SECONDS if len(batch) > 1 else 0.4)
    print()
    return rows


def duplicate_target(row: dict):
    """The bug this Duplicate ticket duplicates."""
    for link in row["links"]:
        if link["type"] == "Duplicate" and (link["label"] or "").lower().startswith("duplicates"):
            return link["key"]
    for link in row["links"]:                       # some links are written the other way round
        if link["type"] == "Duplicate":
            return link["key"]
    return None


def main():
    parser = argparse.ArgumentParser(description="Download Mojira tickets for the end-to-end test set")
    parser.add_argument("--duplicates", type=int, default=2500, help="Duplicate tickets to download")
    parser.add_argument("--others", type=int, default=150, help="Incomplete tickets to download")
    parser.add_argument("--redo", action="store_true")
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    if args.redo:
        for path in RAW.glob("*.jsonl"):
            path.unlink()
    skip = stage1_keys()
    print(f"Skipping {len(skip)} tickets that Stage 1 can train on.\n")

    # 1. Duplicates, and the bugs they duplicate
    duplicates = collect_resolution("Duplicate", RAW / "duplicates.jsonl", args.duplicates, skip, check_fields=True)
    targets = Counter(t for t in map(duplicate_target, duplicates) if t)
    print(f"  {len(targets)} bugs have duplicates here; {sum(n >= 2 for n in targets.values())} have 2 or more")
    tickets = fetch_keys([k for k, _ in targets.most_common()], RAW / "tickets.jsonl", "Bugs that duplicates point to")

    # 2. The bugs linked to those ("relates to"), and the bugs linked to those in turn (two steps,
    #    so a whole group of linked bugs is downloaded): candidates for a shared root cause
    for step in ("Bugs linked to them (relates to)", "Bugs linked to those (second step)"):
        by_key = {t["key"]: t for t in tickets}
        related = [l["key"] for t in tickets for l in t["links"] if l["type"] == "Relates" and l["key"] not in by_key]
        tickets = fetch_keys(related, RAW / "tickets.jsonl", step)
    priority = Counter(t["mojang_priority"] for t in tickets)
    print(f"  {len(tickets)} bugs; Mojang Priority: {dict(priority)}")

    # 3. Missing info (Stage 1). Spam comes from Stage 1's feedback.minecraft.net posts, not from Mojira.
    collect_resolution("Incomplete", RAW / "incomplete.jsonl", args.others, skip)
    print("\nDone. Next: python build_test_set.py")


if __name__ == "__main__":
    sys.exit(main())
