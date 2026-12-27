"""
Download Minecraft: Java Edition tickets from Mojira (Mojang's public bug tracker) for
the Stage 1 Minecraft dataset. Run this on your own computer (it needs internet):

    cd Stage1
    python tools/collect_mojira.py

It saves one file per resolution in data/minecraft/raw/:

    mojira_fixed.jsonl              valid_bug     Mojang reproduced it and fixed it
    mojira_incomplete.jsonl         missing_info  "The problem is not completely described"
                                                  (on the new Mojira: "Awaiting Response")
(Spam comes from feedback.minecraft.net instead, see collect_feedback.py: Mojira's Invalid and
Works As Intended tickets are written as bug reports, so they are not used.)

The labels are Mojang's own resolutions, set by their moderators, not by us.

It uses the same public endpoint as the bugs.mojang.com website, with no account or key.
It goes page by page (newest first), waits between requests, and can be stopped and run
again: it continues where it stopped. Use --redo to download everything again.
If a search comes back empty, it prints what the server answered (send that to us).

    python tools/collect_mojira.py --per-resolution 400 --since 2019-01-01
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://bugs.mojang.com/api/jql-search-post"
PROJECT = "MC"                                  # MC = Minecraft: Java Edition
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "minecraft" / "raw"

# Resolution on Mojira -> file name. How many of each to download is set by --per-resolution
# (more than the dataset needs, because build_minecraft_dataset.py drops short, non-English
# and duplicate tickets).
RESOLUTIONS = {
    "Fixed": "mojira_fixed",
    "Incomplete": "mojira_incomplete",
}
DEFAULT_COUNTS = {"Fixed": 900, "Incomplete": 450}
# Names to try on Mojira, in order. The new Mojira (Jira Cloud, 2025) shows tickets that lacked
# information as "Awaiting Response" (awaiting response from the reporter).
NAMES = {"Fixed": ["Fixed"], "Incomplete": ["Incomplete", "Awaiting Response"]}

PAGE_SIZE = 50
PAUSE_SECONDS = 1.5          # between requests, to be polite to Mojang's server


def adf_to_text(node) -> str:
    """
    Mojira descriptions are in Atlassian Document Format (nested JSON). Keep the text,
    with line breaks between paragraphs and list items. Code blocks (logs, crash reports)
    are left out: they are not something a player writes.
    """
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    kind = node.get("type")
    if kind == "text":
        return node.get("text", "")
    if kind in ("hardBreak",):
        return "\n"
    if kind in ("codeBlock", "media", "mediaSingle", "mediaGroup", "inlineCard", "emoji", "mention"):
        return ""
    inner = "".join(adf_to_text(child) for child in node.get("content", []))
    if kind in ("paragraph", "heading", "listItem", "blockquote", "tableRow", "panel"):
        return inner.strip() + "\n"
    return inner


def search(jql: str, page: int) -> dict:
    """One page of results (page counts from 0). Returns the whole answer."""
    body = json.dumps({"advanced": True, "project": PROJECT, "search": jql,
                       "maxResults": PAGE_SIZE, "page": page}).encode()
    request = urllib.request.Request(API, data=body, method="POST", headers={
        "Content-Type": "application/json", "Accept": "application/json",
        "User-Agent": "Bugroup student project (bug report triage dataset)"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code in (429, 500, 502, 503, 504) and attempt < 3:
                wait = 10 * (attempt + 1)
                print(f"\n  server answered {error.code}, waiting {wait} s and trying again")
                time.sleep(wait)
                continue
            raise SystemExit(f"Mojira answered {error.code}: {error.read()[:300]!r}\nQuery: {jql}")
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


def to_row(issue: dict, resolution: str) -> dict:
    f = issue.get("fields", {})
    return {
        "key": issue["key"],
        "summary": (f.get("summary") or "").strip(),
        "description": adf_to_text(f.get("description")).strip(),
        "resolution": resolution,
        "mojira_resolution": (f.get("resolution") or {}).get("name"),
        "status": (f.get("status") or {}).get("name"),
        "confirmation": (f.get("customfield_10054") or {}).get("value"),
        "created": f.get("created"),
        "versions": [v.get("name") for v in f.get("versions") or []],
    }


def collect(resolution: str, wanted: int, since: str, redo: bool):
    path = OUT_DIR / f"{RESOLUTIONS[resolution]}.jsonl"
    rows = []
    if path.exists() and not redo:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) >= wanted:
        print(f"{resolution:<18} {len(rows)} already downloaded")
        return
    seen = {r["key"] for r in rows}

    # The endpoint already limits searches to the MC project ("project = MC" in the query makes it
    # return nothing). Try the query with date and order, then simpler forms, and keep the first
    # one that returns tickets. Without the date in the query, old tickets are skipped here.
    jql, local_date = None, False
    for name in NAMES[resolution]:
        for query, by_hand in [(f'resolution = "{name}" AND created >= "{since}" ORDER BY key DESC', False),
                               (f'resolution = "{name}" AND created >= "{since}"', False),
                               (f'resolution = "{name}" ORDER BY key DESC', True),
                               (f'resolution = "{name}"', True)]:
            if search(query, 0).get("issues"):
                jql, local_date = query, by_hand
                break
            time.sleep(PAUSE_SECONDS)
        if jql:
            break
    if not jql:
        print(f"{resolution:<18} no search returned tickets (tried {', '.join(NAMES[resolution])}); skipped")
        return
    print(f"{resolution:<18} using: {jql}" + ("  (dates checked here)" if local_date else ""))
    page = len(rows) // PAGE_SIZE          # continue about where we stopped (duplicates are skipped)

    with open(path, "a", encoding="utf-8") as out:
        while len(rows) < wanted:
            answer = search(jql, page)
            issues = answer.get("issues") or []
            if not issues:
                print(f"\n  no more {resolution} tickets")
                break
            for issue in issues:
                if issue.get("key") in seen or not str(issue.get("key", "")).startswith(PROJECT + "-"):
                    continue
                row = to_row(issue, resolution)
                if local_date and (row["created"] or "")[:10] < since:
                    continue
                seen.add(row["key"])
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"\r{resolution:<18} {len(rows)}/{wanted}  (page {page + 1}, down to {issues[-1]['key']})",
                  end="", flush=True)
            if local_date and "ORDER BY key DESC" in jql and all(
                    (((i.get("fields") or {}).get("created")) or "")[:10] < since for i in issues):
                print(f"\n  reached tickets older than {since}")
                break
            if not has_next(answer, len(issues)):
                print(f"\n  that was the last page of {resolution} tickets")
                break
            page += 1
            time.sleep(PAUSE_SECONDS)
    print(f"\r{resolution:<18} {len(rows)} saved to {path.name}" + " " * 20)


def main():
    parser = argparse.ArgumentParser(description="Download Minecraft Java tickets from Mojira")
    parser.add_argument("--per-resolution", type=int, default=None,
                        help="How many tickets of each resolution (default: Fixed 900, Incomplete 450)")
    parser.add_argument("--since", default="2019-01-01", help="Only tickets created on or after this date")
    parser.add_argument("--redo", action="store_true", help="Download again from scratch")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.redo:
        for name in RESOLUTIONS.values():
            (OUT_DIR / f"{name}.jsonl").unlink(missing_ok=True)
    print(f"Mojira, project {PROJECT} (Java Edition), created since {args.since}")
    for resolution in RESOLUTIONS:
        collect(resolution, args.per_resolution or DEFAULT_COUNTS[resolution], args.since, args.redo)
    print(f"\nDone. Next: python tools/build_minecraft_dataset.py")


if __name__ == "__main__":
    sys.exit(main())
