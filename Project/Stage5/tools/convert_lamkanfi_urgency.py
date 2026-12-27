"""
Build Stage 5's Mozilla test data from the Eclipse & Mozilla Defect Tracking Dataset
(Lamkanfi et al., MSR 2013), the same download Stage 4 uses.

Keeps Mozilla bugs that were resolved FIXED and have a final priority P1 to P5 and a
final severity (blocker ... trivial; "enhancement" is dropped). That gives 19,133 bugs.

    python tools/convert_lamkanfi_urgency.py <folder>/v02/mozilla data/mozilla/mozilla_urgency.csv

Columns: bug_id, priority (1 = P1 ... 5 = P5), bugzilla_severity, severity (1 to 4),
cc_count (how many people were added to the CC list; N = 1 + cc_count).
The rows keep the order of the dataset's files, so the split in evaluate_mozilla.py
gives the same numbers on every computer.
"""
import csv
import json
import sys
from pathlib import Path

SEVERITY = {"blocker": 4, "critical": 4, "major": 3, "normal": 2, "minor": 1, "trivial": 1}
PRIORITIES = {"P1", "P2", "P3", "P4", "P5"}


def last(history, bug_id):
    """The final value of a field: the last change with a value."""
    values = [x["what"] for x in history.get(bug_id, []) if x["what"]]
    return values[-1] if values else ""


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    load = lambda name: json.load(open(src / f"{name}.json", encoding="utf-8"))[name]
    reports, priority, severity, cc = load("reports"), load("priority"), load("severity"), load("cc")

    rows = []
    for bug_id, report in reports.items():
        if report.get("current_resolution") != "FIXED":
            continue
        p, s = last(priority, bug_id), last(severity, bug_id).lower()
        if p not in PRIORITIES or s not in SEVERITY:
            continue
        added = [x for x in cc.get(bug_id, []) if x["what"]]
        rows.append({"bug_id": f"mozilla-{bug_id}", "priority": int(p[1]), "bugzilla_severity": s,
                     "severity": SEVERITY[s], "cc_count": len(added)})

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} bugs written to {out}")


if __name__ == "__main__":
    main()
