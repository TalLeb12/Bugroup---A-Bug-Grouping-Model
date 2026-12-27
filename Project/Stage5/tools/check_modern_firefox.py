"""
Why Stage 5 uses older Mozilla data (midterm slide 16, the "≈ 0.0" card):
in modern Firefox, priority follows release plans, not severity.

Downloads fixed Firefox bugs from bugzilla.mozilla.org (public REST API, no key needed)
and prints the Spearman between priority and severity. Needs internet.

    python tools/check_modern_firefox.py --since 2021-01-01 --max-bugs 5000

Modern severity is S1 (worst) to S4; priority is P1 (most urgent) to P5.
Bugs with "--" or "N/A" in either field are skipped.
"""
import argparse
import json
import urllib.parse
import urllib.request

from scipy.stats import spearmanr

API = "https://bugzilla.mozilla.org/rest/bug"
SEVERITY = {"S1": 4, "S2": 3, "S3": 2, "S4": 1}
PRIORITY = {"P1": 1, "P2": 2, "P3": 3, "P4": 4, "P5": 5}


def fetch(since, max_bugs, page=1000):
    bugs, offset = [], 0
    while len(bugs) < max_bugs:
        query = urllib.parse.urlencode({
            "product": "Firefox", "resolution": "FIXED", "creation_time": since,
            "include_fields": "id,priority,severity", "limit": page, "offset": offset, "order": "bug_id"})
        with urllib.request.urlopen(f"{API}?{query}", timeout=60) as response:
            batch = json.load(response)["bugs"]
        if not batch:
            break
        bugs += batch
        offset += page
        print(f"  {len(bugs)} bugs downloaded")
    return bugs[:max_bugs]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--since", default="2021-01-01")
    parser.add_argument("--max-bugs", type=int, default=5000)
    args = parser.parse_args()

    bugs = fetch(args.since, args.max_bugs)
    usable = [b for b in bugs if b.get("priority") in PRIORITY and b.get("severity") in SEVERITY]
    if len(usable) < 30:
        raise SystemExit(f"Only {len(usable)} bugs have both a priority and a severity: too few to measure.")
    rho = spearmanr([SEVERITY[b["severity"]] for b in usable], [-PRIORITY[b["priority"]] for b in usable]).statistic
    print(f"\nFixed Firefox bugs since {args.since}: {len(bugs)}, with priority and severity: {len(usable)}")
    print(f"Spearman, severity vs priority: {rho:.3f}  (near 0 = priority does not follow severity)")


if __name__ == "__main__":
    main()
