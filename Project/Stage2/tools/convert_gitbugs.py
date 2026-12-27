"""Convert GitBugs (Patil, 2025) duplicate reports into Stage 2's JSONL format:
{"bug_id", "report", "structured", + source metadata}.

Usage: python convert_gitbugs.py <gitbugs repo> <out.jsonl> [max reports per group] [singles per project]

- Projects: Firefox and Thunderbird (end-user apps, closest to player reports).
- Only HUMAN-written reports: reports filed by programs are removed (CI test failures
  "Intermittent <test> | <message>", Treeherder logs, "**Filed by:**" sheriff template, raw task logs,
  crash reports with only the automatic crash-stats link and no human text).
- GitBugs lists (report -> original it duplicates). Reports that point to the same original
  form one group (one bug_id); the original is included when it is in the dataset.
- Every human-written duplicate group is used, at most MAX_GROUP reports each (a group of 44
  would otherwise give ~950 training pairs and dominate training).
- Distractors: human-written FIXED reports with no duplicates, as single-report bugs.
- `structured` is filled by a rule-based parser of Bugzilla's form (Steps to reproduce /
  Actual results), NOT by Stage 1B.
"""
import sys, re, json, random, collections
import pandas as pd
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
MAX_GROUP = int(sys.argv[3]) if len(sys.argv) > 3 else 10
N_SINGLE = int(sys.argv[4]) if len(sys.argv) > 4 else None   # per project; default = as many as groups
random.seed(42)
PROJECTS = {"firefox": ("firefox/Firefox_bugs.csv.zip", "firefox/Firefox_bugs-combined.csv"),
            "thunderbird": ("thunderbird/Thunderbird_bugs.csv", "thunderbird/Thunderbird_bugs-combined.csv")}


CI_FAILURE = re.compile(r"\s*(Intermittent|Perma)\s+(.*\||\S*[/\\:]|\[|[A-Z]\w*(Error|Exception)\b|ABORT|ASSERTION|Assertion|SUMMARY|TV |TEST-)")
CRASH_TEMPLATE = re.compile(r"```[\s\S]*?```|^[ \t]*(Crash report|MOZ_CRASH Reason|Reason|Top \d+ frames|Maybe Fennec)[^\n]*$|https?://\S+",
                            re.M | re.I)


def written_by_program(summary, desc):
    """Reports filed by programs, not people:
    - CI test failures ("Intermittent <test path> | <message>", "Perma ...", "Intermittent ABORT: ...")
    - sheriff / Treeherder templates and raw task logs
    - crash reports that are only crash-stats' automatic template (link, reason, stack frames)
    """
    if CI_FAILURE.match(summary):
        return True
    if re.search(r"treeherder|\*\*Filed by:\*\*|\[task 20\d\d-", desc, re.I):
        return True
    if re.search(r"crash-stats\.mozilla\.(com|org)/report", desc, re.I):
        return len(CRASH_TEMPLATE.sub("", desc).strip()) < 40
    return False


SEC = re.compile(r"^\s*(steps to reproduce|actual results|expected results)\s*:\s*$", re.I | re.M)


def sections(desc):
    parts = SEC.split(desc); d = {}
    for i in range(1, len(parts) - 1, 2):
        d[parts[i].lower()] = parts[i + 1].strip()
    return d


def clean(s, n=400):
    s = re.sub(r"\s+", " ", s or "").strip()
    return s[:n].rsplit(" ", 1)[0] + "..." if len(s) > n else s


def structured(summary, desc):
    sec = sections(desc)
    steps = [clean(x, 150) for x in re.split(r"\n\s*(?:\d+[.)]|[-*])\s+|\n{2,}", sec.get("steps to reproduce", "")) if clean(x)]
    actual = clean(sec.get("actual results", ""), 300)
    what = summary.strip() + (f" ({actual})" if actual and actual.lower() != summary.strip().lower() else "")
    return {"missing_info": False, "steps": steps[:6], "what_happened": what, "location": None, "frequency": "unknown"}


def report_text(summary, desc):
    return clean(f"{summary.strip()}. {re.sub(r'User Agent:.*?\n', '', desc)}", 600)


rows, stats = [], {}
for proj, (bugs_f, pairs_f) in PROJECTS.items():
    bugs = pd.read_csv(root / bugs_f, compression="zip" if bugs_f.endswith(".zip") else None)
    bugs["id"] = pd.to_numeric(bugs["Issue id"], errors="coerce")
    bugs = bugs.dropna(subset=["id", "Summary"]).drop_duplicates("id")
    bugs["Description"] = bugs["Description"].fillna("").astype(str)
    bugs["Summary"] = bugs["Summary"].astype(str)
    bugs["program"] = [written_by_program(s, d) for s, d in zip(bugs["Summary"], bugs["Description"])]
    bugs = bugs.set_index("id")
    human = set(bugs.index[~bugs["program"]])

    pairs = pd.read_csv(root / pairs_f)
    groups = collections.defaultdict(set)
    for report, original in zip(pairs["Issue id"], pairs["Duplicate id"]):
        if report in human:
            groups[original].add(report)
            if original in human:
                groups[original].add(original)
    groups = {k: sorted(v) for k, v in groups.items() if len(v) >= 2}

    in_pairs = set(pairs["Issue id"]) | set(pairs["Duplicate id"])
    singles = [i for i in sorted(human) if i not in in_pairs and bugs.at[i, "Resolution"] == "FIXED"]
    random.shuffle(singles)
    singles = singles[:N_SINGLE or len(groups)]

    for original, members in groups.items():
        random.shuffle(members)
        for i in members[:MAX_GROUP]:
            r = bugs.loc[i]
            rows.append({"bug_id": f"{proj}-group-{int(original)}", "report": report_text(r["Summary"], r["Description"]),
                         "structured": structured(r["Summary"], r["Description"]),
                         "source": "GitBugs", "project": proj, "issue_id": int(i), "resolution": r["Resolution"]})
    for i in singles:
        r = bugs.loc[i]
        rows.append({"bug_id": f"{proj}-single-{int(i)}", "report": report_text(r["Summary"], r["Description"]),
                     "structured": structured(r["Summary"], r["Description"]),
                     "source": "GitBugs", "project": proj, "issue_id": int(i), "resolution": r["Resolution"]})
    stats[proj] = dict(reports=len(bugs), by_program=int(bugs["program"].sum()), groups=len(groups),
                       capped=sum(len(v) > MAX_GROUP for v in groups.values()), singles=len(singles))
    print(proj, stats[proj])

random.shuffle(rows)
with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
sizes = collections.Counter(r["bug_id"] for r in rows)
pairs_total = sum(s * (s - 1) // 2 for s in sizes.values())
print(f"written {len(rows)} reports, {len(sizes)} bugs, {sum(s > 1 for s in sizes.values())} with duplicates, "
      f"{pairs_total} duplicate pairs; group sizes: {sorted(collections.Counter(sizes.values()).items())}")
