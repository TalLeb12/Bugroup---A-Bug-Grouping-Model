"""
Build the Stage 1 Minecraft dataset: 1,000 reports, with a fixed 70 / 15 / 15 split.

    cd Stage1
    python tools/collect_mojira.py              (once, needs internet)
    python tools/collect_feedback.py            (once, needs internet)
    (tick the vague complaints in data/minecraft/feedback_complaints_to_check.csv)
    python tools/build_minecraft_dataset.py

Inputs
    data/minecraft/raw/mojira_*.jsonl                  from collect_mojira.py
    data/minecraft/raw/feedback_posts.jsonl            from collect_feedback.py (feedback.minecraft.net)
    data/minecraft/feedback_complaints_to_check.csv    keep = yes: a vague "it's broken" post

Output
    data/minecraft/minecraft_reports.csv        text, label, source, source_id, split
    data/minecraft/DATASET.md                   what is in it, counted

How the 1,000 are made up (shares in MIX below):
    valid_bug     500   Mojira, resolved Fixed
    spam          250   Minecraft Feedback suggestions and opinions (feedback.minecraft.net): text that is
                        not a bug report. Mojira Invalid / Works As Intended tickets are NOT used: they are
                        written as bug reports, so they taught the model that good bug reports can be spam.
    missing_info  250   every feedback post you ticked "yes" (all of them are used), then
                        TITLES ONLY of real bugs (Mojira Fixed tickets not used as valid_bug)
                        up to 62 together, and Mojira Incomplete tickets for the rest (188 or more)
A title alone is a real bug with the details taken away: "Hoppers stop pulling items" says what
is wrong, but not where, how or in which version. --no-titles fills with Incomplete tickets instead.

The split is stratified by label AND source, so train, validation and test each have the same
mix (a test set full of feedback posts would be too easy). It is saved in the `split` column, so
every model trains and is tested on exactly the same reports.
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

STAGE1 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STAGE1))
import config  # noqa: E402

DATA = STAGE1 / "data" / "minecraft"
RAW = DATA / "raw"
FEEDBACK = RAW / "feedback_posts.jsonl"
CHECKED = DATA / "feedback_complaints_to_check.csv"
OUT = DATA / "minecraft_reports.csv"
TEST_SET = STAGE1.parent / "test_dataset" / "test_reports.csv"   # never train on the end-to-end test

TOTAL = 1000
# label -> [(source, share of the label)]. Sources: Mojira resolutions, or feedback-site post kinds.
MIX = {
    "valid_bug":    {"share": 0.50, "sources": [("mojira_fixed", 1.00)]},
    "spam":         {"share": 0.25, "sources": [("feedback_suggestion", 1.00)]},
    "missing_info": {"share": 0.25, "sources": [("mojira_incomplete", 0.75), ("feedback_complaint", 0.25)]},
}
# What fills in when a source runs short (nothing: spam must not come from bug-shaped tickets).
FALLBACK = {}
# missing_info: how many places go to ticked posts + bug titles together (the rest: Incomplete).
EXTRA_MISSING_INFO = 62

MIN_CHARS = 25          # shorter than this says nothing
MIN_TITLE_CHARS = 15    # for the title-only bugs
MAX_CHARS = 1000        # long tickets are cut (the transformer reads about 128 tokens anyway)


# ---------------------------------------------------------------- cleaning
URL = re.compile(r"https?://\S+|www\.\S+")
JIRA_MARKUP = re.compile(r"\{(code|noformat|quote|color)[^}]*\}|\[~[^\]]*\]|!\S+\.(png|jpe?g|gif)!", re.I)


def clean(text: str) -> str:
    text = URL.sub("", str(text or ""))
    text = JIRA_MARKUP.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " | ", text.strip())      # keep line breaks visible but on one line
    text = re.sub(r"(\s*\|\s*)+", " | ", text).strip(" |")
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS].rsplit(" ", 1)[0] + " ..."
    return text


def looks_english(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.9


def ticket_text(row: dict) -> str:
    """What a player wrote: the title, then the description."""
    summary, description = row["summary"].strip(), row["description"].strip()
    return clean(f"{summary}. {description}" if description else summary)


# ---------------------------------------------------------------- loading
def load_jsonl(name):
    path = RAW / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_pools():
    pools = {"mojira_fixed": [], "mojira_incomplete": [],
             "feedback_suggestion": [], "feedback_complaint": [], "mojira_title_only": []}
    for name, pool in [("mojira_fixed", "mojira_fixed"), ("mojira_incomplete", "mojira_incomplete")]:
        for row in load_jsonl(name):
            pools[pool].append({"text": ticket_text(row), "source_id": row["key"],
                                "detail": row.get("resolution", "")})
            if name == "mojira_fixed":     # the same real bug, title only (never with its full version)
                pools["mojira_title_only"].append({"text": clean(row["summary"]), "source_id": row["key"],
                                                   "detail": "title only"})
    # Feedback posts: the ones that might be complaints are only used if ticked (keep = yes);
    # the rest are suggestions and opinions, so not bug reports.
    listed = set()
    if CHECKED.exists():
        listed = {post_id_of(row) for row in pd.read_csv(CHECKED, dtype=str, keep_default_na=False,
                                                          encoding="utf-8-sig").to_dict("records")}
    for post in load_jsonl("feedback_posts"):
        text = f"{post['title']}. {post['details']}" if post["details"] else post["title"]
        if not post["complaint_candidate"] and str(post["id"]) not in listed and reads_as_suggestion(text):
            pools["feedback_suggestion"].append({"text": clean(text), "source_id": f"feedback-{post['id']}",
                                                 "detail": post["topic"]})
    if CHECKED.exists():
        checked = pd.read_csv(CHECKED, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        for _, row in checked.iterrows():
            if row["keep"].strip().lower() in ("yes", "y", "1", "x", "true"):
                pools["feedback_complaint"].append({"text": clean(row["text"]), "source_id": f"feedback-{post_id_of(row)}",
                                                    "detail": row["topic"]})
    return pools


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
    """The post's id, read from its link: Excel rounds long numbers (49174280230925 becomes 4.91743E+13)
    when the check file is saved, but the link keeps the full id."""
    found = re.search(r"/posts/(\d+)", str(row.get("url", "")))
    return found.group(1) if found else str(row.get("post_id", "")).strip()


def test_set_ids() -> set:
    """Tickets and posts in the end-to-end test set (test_dataset/): never used for training."""
    if not TEST_SET.exists():
        return set()
    with open(TEST_SET, newline="", encoding="utf-8") as f:
        return {row["source_id"].removesuffix("-title") for row in csv.DictReader(f)}


def filter_pool(rows, seen_texts, min_chars=MIN_CHARS, skip=frozenset()):
    kept = []
    for row in rows:
        if row["source_id"] in skip:
            continue
        key = re.sub(r"\W+", " ", row["text"].lower()).strip()
        if len(row["text"]) < min_chars or not looks_english(row["text"]) or key in seen_texts:
            continue
        seen_texts.add(key)
        kept.append(row)
    return kept


# ---------------------------------------------------------------- building
def targets(total):
    """How many rows each (label, source) gets, adding up to exactly `total`."""
    wanted = {}
    for label, mix in MIX.items():
        n_label = round(total * mix["share"])
        sources = mix["sources"]
        counts = [round(n_label * share) for _, share in sources]
        counts[0] += n_label - sum(counts)
        for (source, _), n in zip(sources, counts):
            wanted[(label, source)] = n
    return wanted


def main():
    parser = argparse.ArgumentParser(description="Build the Stage 1 Minecraft dataset")
    parser.add_argument("--total", type=int, default=TOTAL)
    parser.add_argument("--no-fill", action="store_true",
                        help="Stop instead of filling missing feedback suggestions with Mojira tickets")
    parser.add_argument("--no-titles", action="store_true",
                        help="Fill missing_info with Mojira Incomplete tickets only (no title-only bugs)")
    args = parser.parse_args()

    rng = random.Random(config.RANDOM_SEED)
    seen = set()
    skip = test_set_ids()
    if skip:
        print(f"Leaving out {len(skip)} tickets and posts that are in the end-to-end test set.")
    pools = {name: filter_pool(rows, seen, MIN_TITLE_CHARS if name == "mojira_title_only" else MIN_CHARS, skip)
             for name, rows in load_pools().items()}
    for rows in pools.values():
        rng.shuffle(rows)
    print("Usable after cleaning (short, non-English and duplicate texts dropped):")
    for name, rows in pools.items():
        print(f"  {name:<22} {len(rows)}")

    wanted = targets(args.total)
    # A feedback source that is short is filled from the Mojira source of the same label.
    for (label, source), n in list(wanted.items()):
        if source in FALLBACK and len(pools[source]) < n:
            missing = n - len(pools[source])
            if args.no_fill:
                raise SystemExit(f"Need {n} {source}, have {len(pools[source])}. "
                                 + (f"Tick more in {CHECKED.name}." if source == "feedback_complaint"
                                    else "Run tools/collect_feedback.py --per-topic 150."))
            print(f"note: {missing} {source} missing; filled with {FALLBACK[source]}. "
                  + (f"Tick more in {CHECKED.name} and build again." if source == "feedback_complaint"
                     else "Download more with tools/collect_feedback.py --per-topic 150."))
            wanted[(label, source)] = len(pools[source])
            wanted[(label, FALLBACK[source])] += missing

    # missing_info: all ticked posts, then bug titles up to EXTRA_MISSING_INFO, then Incomplete.
    n_missing = wanted.pop(("missing_info", "feedback_complaint")) + wanted.pop(("missing_info", "mojira_incomplete"))
    ticked = min(len(pools["feedback_complaint"]), n_missing)
    titles = 0 if args.no_titles else max(0, min(EXTRA_MISSING_INFO, n_missing) - ticked)
    wanted[("missing_info", "feedback_complaint")] = ticked
    wanted[("missing_info", "mojira_incomplete")] = n_missing - ticked - titles
    wanted[("missing_info", "mojira_title_only")] = titles        # last: after valid_bug took its tickets
    print(f"missing_info: {ticked} ticked posts, {titles} bug titles, {n_missing - ticked - titles} Incomplete tickets")

    rows, used = [], set()
    for (label, source), n in wanted.items():
        if source == "mojira_title_only":     # never the title of a ticket already in the dataset
            pools[source] = [i for i in pools[source] if i["source_id"] not in used]
        if len(pools[source]) < n:
            raise SystemExit(f"Need {n} {source}, have {len(pools[source])}. Download more: "
                             f"python tools/collect_mojira.py --per-resolution {n * 2}")
        for item in pools[source][:n]:
            rows.append({"text": item["text"], "label": label, "source": source,
                         "source_id": item["source_id"], "detail": item["detail"]})
            used.add(item["source_id"])
        pools[source] = pools[source][n:]          # a row is never used twice
    df = pd.DataFrame(rows)

    # 70 / 15 / 15, stratified by label and source. A source with too few rows to split
    # (a handful of ticked posts) shares its label's group.
    strata = df["label"] + "/" + df["source"]
    small = strata.map(strata.value_counts()) < 7
    strata[small] = df.loc[small, "label"] + "/small"
    if (strata.map(strata.value_counts()) < 7).any():
        strata = df["label"].copy()
    rest, test = train_test_split(df, test_size=config.TEST_FRACTION, stratify=strata,
                                  random_state=config.RANDOM_SEED)
    train, val = train_test_split(rest, test_size=config.VAL_FRACTION / (1 - config.TEST_FRACTION),
                                  stratify=strata[rest.index], random_state=config.RANDOM_SEED)
    df.loc[train.index, "split"], df.loc[val.index, "split"], df.loc[test.index, "split"] = "train", "validation", "test"
    df = df.sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)

    DATA.mkdir(parents=True, exist_ok=True)
    df[["text", "label", "source", "source_id", "split"]].to_csv(OUT, index=False, quoting=csv.QUOTE_MINIMAL)
    write_card(df)
    print(f"\nSaved {len(df)} reports to {OUT}")
    print(pd.crosstab([df["label"], df["source"]], df["split"], margins=True).to_string())
    print(f"\nTrain on it:  python -m stage1a_classifier.train --model transformer "
          f"--data data/minecraft/minecraft_reports.csv --save-as minecraft_transformer")


def write_card(df):
    counts = pd.crosstab([df["label"], df["source"]], df["split"], margins=True)
    chars = df.assign(n=df["text"].str.len()).groupby("label")["n"].median()
    lines = ["# Stage 1 Minecraft dataset", "",
             f"{len(df)} reports about Minecraft: Java Edition, split "
             f"{(df.split == 'train').sum()} / {(df.split == 'validation').sum()} / {(df.split == 'test').sum()} "
             "(train / validation / test), stratified by label and source.", "",
             "| Label | Source | Where it comes from |", "|---|---|---|",
             "| valid_bug | mojira_fixed | Mojira tickets resolved **Fixed** (Mojang reproduced and fixed them) |",
             "| spam | feedback_suggestion | Posts on feedback.minecraft.net (Mojang's feature-suggestion site): suggestions and opinions, never bug reports |",
             "| missing_info | mojira_incomplete | Mojira tickets resolved **Incomplete** (not completely described) |",
             "| missing_info | feedback_complaint | feedback.minecraft.net posts that say something is broken, with no details (checked by hand) |",
             "| missing_info | mojira_title_only | Title only of a Mojira Fixed ticket (a real bug, details taken away); never a ticket also used as valid_bug |",
             "", "## Counts", "", "```", counts.to_string(), "```", "",
             "## Median length (characters)", "", "```", chars.to_string(), "```", "",
             "Text = ticket title + description (code blocks, links and markup removed, cut at "
             f"{MAX_CHARS} characters), or the feedback post's title + text.", "",
             "## Things to keep in mind", "",
             "- The Mojira labels are Mojang's resolutions, not ours. A few will look wrong "
             "(an Incomplete ticket can describe its bug well enough).",
             "- Spam is only feedback.minecraft.net posts; Mojira Invalid / Works As Intended tickets are not used, "
             "because they are written as bug reports.",
             "- feedback_complaint (ticked by hand) and mojira_title_only (details removed by us) are our labels; "
             "every other label is Mojang's.",
             "- Title-only bugs are short by construction. Check that the model does not just learn "
             "'short = missing_info': compare its errors on mojira_title_only and mojira_incomplete.",
             "- Mojira tickets often follow a template (Steps to Reproduce, Expected, Observed). "
             "Check that the model does not just learn the template or the text length: "
             "compare errors by source.",
             ""]
    (DATA / "DATASET.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
