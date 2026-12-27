"""Convert the Eclipse & Mozilla Defect Tracking Dataset (Lamkanfi et al., MSR 2013)
into Stage 4's training CSV (text, severity + metadata columns).
Keeps only bugs resolved FIXED, uses the final title and final severity, drops 'enhancement'."""
import json, sys, csv, random, collections
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
CAP = 5000  # per Bugzilla severity label, so the file stays small; Stage 4 caps per level again
MAP = {"blocker":"very_high","critical":"very_high","major":"high","normal":"medium","minor":"low","trivial":"low"}
def last(d, k):
    v = [x["what"] for x in d.get(k, []) if x["what"]]
    return v[-1] if v else ""
rows = []
for proj in ["eclipse", "mozilla"]:
    L = lambda f: json.load(open(src/proj/f"{f}.json"))[f]
    reports, sev, desc, prod, comp = L("reports"), L("severity"), L("short_desc"), L("product"), L("component")
    for bid, r in reports.items():
        if r.get("current_resolution") != "FIXED": continue
        s = last(sev, bid).lower(); t = last(desc, bid).strip()
        if s not in MAP or len(t) < 10: continue
        rows.append({"bug_id": f"{proj}-{bid}", "project": proj, "product": last(prod, bid),
                     "component": last(comp, bid), "text": t, "bugzilla_severity": s, "severity": MAP[s]})
print("fixed bugs with usable severity:", len(rows))
print("all, by bugzilla label:", collections.Counter(r["bugzilla_severity"] for r in rows))
random.seed(42)
by = collections.defaultdict(list)
for r in rows: by[r["bugzilla_severity"]].append(r)
kept = []
for k, g in by.items():
    random.shuffle(g); kept += g[:CAP]
seen=set(); final=[]
for r in kept:
    key=r["text"].lower()
    if key in seen: continue
    seen.add(key); final.append(r)
random.shuffle(final)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(final[0].keys())); w.writeheader(); w.writerows(final)
print("written:", len(final), collections.Counter(r["severity"] for r in final), collections.Counter(r["project"] for r in final))
