"""
Download posts from the official Minecraft Feedback site (feedback.minecraft.net) for the
Stage 1 Minecraft dataset. Run this on your own computer (it needs internet):

    cd Stage1
    python tools/collect_feedback.py

The site is Mojang's place for players to suggest features. It runs on Zendesk, and this
uses Zendesk's official public API (read only, no account or key).

It saves:
    data/minecraft/raw/feedback_posts.jsonl
        every downloaded post. Posts that are not complaints are suggestions or opinions:
        not bug reports, so they become "spam" in the dataset.
    data/minecraft/feedback_complaints_to_check.csv
        posts that MIGHT say something is broken ("crash", "not working", "lag"...).
        Open it and put "yes" in the keep column for the ones that complain that something
        is broken but give no details (where, what you did, which version). Those become
        "missing_info". How to decide: data/minecraft/HOW_TO_CHECK_COMPLAINTS.md

Only topics about Java Edition or the whole game are used (Bedrock-only topics, Dungeons,
Education Edition, Marketplace and so on are skipped). Run it again to continue; --redo
starts over. Your "keep" marks are kept when you run it again.
"""
import argparse
import csv
import html
import json
import re
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

SITE = "https://feedback.minecraft.net"
DATA = Path(__file__).resolve().parent.parent / "data" / "minecraft"
RAW = DATA / "raw" / "feedback_posts.jsonl"
CHECK = DATA / "feedback_complaints_to_check.csv"

# Topics left out: not about Java Edition, or not about the game itself.
SKIP_TOPICS = re.compile(r"bedrock|education|dungeons|marketplace|add-ons|switch|editor for|touch controls|"
                         r"website|franchise|community live|scripting|parity|chromebook|playstation|legends", re.I)

# Words that suggest the post says something is broken (it then goes to the check file).
COMPLAINT = re.compile(r"\b(crash\w*|broken|bug\w*|glitch\w*|lag\w*|freez\w*|not work\w*|doesn'?t work|"
                       r"does not work|won'?t (load|start|open|launch|work|let me)|can'?t (load|join|open|play|connect)|"
                       r"error|disappear\w*|stopped working|unplayable|fix (it|this|the game)|stuck|keeps? \w+ing|"
                       r"missing|invisible|black screen|white screen|kicked|corrupt\w*|reset\w*|lost (my|all)|"
                       r"not (loading|showing|saving|spawning)|problem|issue|messed up|janky|stutter\w*)\b", re.I)

# Signs that a post already has the details of a real bug report. Posts with these go to the
# bottom of the check file: they are usually valid bugs, not vague complaints.
DETAIL_HINTS = re.compile(r"\b(\d\.\d+(\.\d+)?|\d{2}w\d{2}[a-z]|snapshot \d|pre-?release|steps?|"
                          r"to reproduce|expected|observed|when (i|you)|every time|coordinates?|x ?= ?-?\d|"
                          r"seed|if you|after (i|you)|then)\b", re.I)

PER_PAGE = 100
PAUSE_SECONDS = 1.0


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in ("p", "br", "li", "div"):
            self.parts.append("\n")


def html_to_text(raw: str) -> str:
    parser = _Text()
    parser.feed(raw or "")
    return re.sub(r"\n\s*\n+", "\n", html.unescape("".join(parser.parts))).strip()


def get(url: str) -> dict:
    request = urllib.request.Request(url, headers={
        "Accept": "application/json", "User-Agent": "Bugroup student project (bug report triage dataset)"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code in (429, 500, 502, 503, 504) and attempt < 3:
                wait = int(error.headers.get("Retry-After", 10 * (attempt + 1)))
                print(f"\n  server answered {error.code}, waiting {wait} s")
                time.sleep(wait)
                continue
            raise SystemExit(f"{url} answered {error.code}")
        except urllib.error.URLError as error:
            if attempt < 3:
                time.sleep(10)
                continue
            raise SystemExit(f"Could not reach {url}: {error}")
    return {}


def topics() -> list[dict]:
    data = get(f"{SITE}/api/v2/community/topics.json?per_page=100")
    return [t for t in data.get("topics", []) if not SKIP_TOPICS.search(t["name"])]


def main():
    parser = argparse.ArgumentParser(description="Download posts from feedback.minecraft.net")
    parser.add_argument("--per-topic", type=int, default=300, help="Newest posts to take from each topic")
    parser.add_argument("--redo", action="store_true", help="Download again from scratch")
    args = parser.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    if args.redo:
        RAW.unlink(missing_ok=True)
    posts = {}
    if RAW.exists():
        for line in RAW.read_text(encoding="utf-8").splitlines():
            if line.strip():
                post = json.loads(line)
                posts[post["id"]] = post

    chosen = topics()
    print(f"Minecraft Feedback: {len(chosen)} topics (Java Edition or whole-game)")
    with open(RAW, "a", encoding="utf-8") as out:
        for topic in chosen:
            have = sum(p["topic"] == topic["name"] for p in posts.values())
            page = 1
            while have < args.per_topic:
                data = get(f"{SITE}/api/v2/community/topics/{topic['id']}/posts.json"
                           f"?per_page={PER_PAGE}&page={page}&sort_by=created_at")
                batch = data.get("posts", [])
                if not batch:
                    break
                for item in batch:
                    if item["id"] in posts or have >= args.per_topic:
                        continue
                    details = html_to_text(item.get("details", ""))
                    post = {"id": item["id"], "topic": topic["name"], "title": item.get("title", "").strip(),
                            "details": details, "status": item.get("status"), "votes": item.get("vote_sum"),
                            "created": item.get("created_at"), "url": item.get("html_url"),
                            "complaint_candidate": bool(COMPLAINT.search(f"{item.get('title', '')}. {details}"))}
                    posts[post["id"]] = post
                    out.write(json.dumps(post, ensure_ascii=False) + "\n")
                    have += 1
                print(f"\r  {topic['name'][:40]:<40} {have}", end="", flush=True)
                if not data.get("next_page"):
                    break
                page += 1
                time.sleep(PAUSE_SECONDS)
            print(f"\r  {topic['name'][:40]:<40} {have}")

    added = write_check_file(posts)
    with open(CHECK, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ticked = sum(r["keep"].strip().lower() in ("yes", "y", "1", "x", "true") for r in rows)
    print(f"\n{len(posts)} posts saved to {RAW}")
    print(f"{CHECK.name}: {len(rows)} possible complaints, {added} new (marked new, at the bottom, vaguest "
          f"first), {ticked} ticked so far (62 are needed).\nThen: python tools/build_minecraft_dataset.py")


def post_text(p: dict) -> str:
    return f"{p['title']}. {p['details']}" if p["details"] else p["title"]


def is_candidate(p: dict) -> bool:
    """Might say something is broken (checked again every run, so new words apply to old posts too)."""
    return bool(COMPLAINT.search(post_text(p)))


def post_id_of(row) -> str:
    """The post's id, read from its link: Excel rounds long numbers (49174280230925 becomes 4.91743E+13)
    when the check file is saved, but the link keeps the full id."""
    found = re.search(r"/posts/(\d+)", str(row.get("url", "")))
    return found.group(1) if found else str(row.get("post_id", "")).strip()


def write_check_file(posts: dict):
    """
    The candidates to check. Rows already in the file keep their place and their keep mark;
    new candidates are added below them, marked new, vaguest first (no detail hints, then shortest).
    """
    old = []
    if CHECK.exists():
        with open(CHECK, newline="", encoding="utf-8-sig") as f:
            old = list(csv.DictReader(f))
    listed = {post_id_of(row) for row in old}
    new = [p for p in posts.values() if is_candidate(p) and str(p["id"]) not in listed]
    new.sort(key=lambda p: (len(DETAIL_HINTS.findall(post_text(p))), len(post_text(p))))
    with open(CHECK, "w", newline="", encoding="utf-8-sig") as f:      # -sig: Excel opens it as UTF-8
        writer = csv.writer(f)
        writer.writerow(["keep", "new", "text", "post_id", "topic", "url"])
        for row in old:
            writer.writerow([row.get("keep", ""), "", row["text"], post_id_of(row), row["topic"], row["url"]])
        for p in new:
            writer.writerow(["", "new", post_text(p), p["id"], p["topic"], p["url"]])
    return len(new)


if __name__ == "__main__":
    main()
