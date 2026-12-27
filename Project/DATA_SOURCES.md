# Added public datasets

Two real public datasets, converted into the formats Stages 2 and 4 already read.
The converters are included so the conversion can be reproduced.

## Stage 4: Eclipse & Mozilla Defect Tracking Dataset

- **File:** `Stage4/data/severity/eclipse_mozilla_severity.csv` (27,582 rows)
- **Source:** Lamkanfi, Pérez, Demeyer. *The Eclipse and Mozilla Defect Tracking Dataset: a Genuine Dataset for Mining Bug Information.* MSR 2013. https://github.com/ansymo/msr2013-bug_dataset
- **Converter:** `Stage4/tools/convert_lamkanfi.py <dataset>/data/v02 <out.csv>`

How it was built:
- Only bugs resolved **FIXED** are kept, because their severity was confirmed by developers.
- Each row uses the bug's **final** title and **final** severity. `enhancement` is dropped.
- At most 5,000 bugs per Bugzilla label are sampled (seed 42), then exact-duplicate titles are removed.
- Columns: `text`, `severity` (our 4 levels), `bugzilla_severity` (original label), `bug_id`, `project`, `product`, `component`. Stage 4 reads `text` + `severity` and ignores the rest.

Label distribution before sampling, across 179,667 fixed bugs: normal 135,256 · major 15,330 · critical 13,781 · minor 7,642 · trivial 4,570 · blocker 3,088. This is strongly imbalanced, which is why `MAX_ROWS_PER_LEVEL` exists.

After the Stage 4 loader caps each level at 5,000: LOW, MEDIUM, HIGH and VERY HIGH have 5,000 rows each, split 14,000 / 3,000 / 3,000.

**Domain shift (for the EDA and limitations):** these are developer-written titles from software projects. They average about 8 words (e.g. "NULL deref in ccsip_subsmanager.c:add_content()"), while our input is player-written game reports. Train on this data, but test on game reports. To do that, move `starter_game_reports.csv` out of `data/severity/` (otherwise it is also trained on) and run:

```
python -m severity.train --model transformer --eval-data data/starter_game_reports.csv
```

First baseline results on the Bugzilla test split (3,000 rows):

| Model | Macro-F1 |
|---|---|
| Rules (game keywords) | 0.165 |
| TF-IDF + logistic regression | ~0.50 |

The game-keyword rules barely transfer to Bugzilla text: they predict MEDIUM for almost everything.

## Stage 2: GitBugs duplicate reports (human-written only)

- **File:** `Stage2/data/gitbugs_human_duplicates.jsonl` (4,471 reports, 2,090 bugs, 1,045 of them with duplicates, 6,035 duplicate pairs)
- **Source:** Patil. *GitBugs: Bug Reports for Duplicate Detection, Retrieval Augmented Generation, Triage, and More.* arXiv:2504.09651, 2025. CC BY 4.0. https://github.com/av9ash/gitbugs
- **Converter:** `Stage2/tools/convert_gitbugs.py <gitbugs repo> <out.jsonl> 10`
- This file replaces the earlier `gitbugs_duplicates.jsonl`, which was a sample and still contained bot-filed reports (about 10%). You can delete the old file.

The proposal's dataset, Lazar et al. (MSR 2014), is hosted on Zenodo, which was not reachable from the environment used. GitBugs was used as the alternative.

How it was built:
- **Projects:** Firefox and Thunderbird. They are end-user apps, so they are the closest of the GitBugs projects to player reports. SeaMonkey has only 14 usable groups, and Mozilla Core has no report texts in GitBugs.
- **Only reports written by people.** Reports filed by programs were removed: 5,090 of 24,824 in Firefox and 1,226 of 15,192 in Thunderbird. These are:
  - CI test failures, e.g. "Intermittent browser/…/test.js | Test timed out", "Perma …", "Intermittent ABORT: …"
  - Sheriff/Treeherder templates ("**Filed by:**") and raw task logs
  - Crash reports that contain only crash-stats' automatic template (link, crash reason, stack frames). Crash reports where a person added a description are kept.
  - Reports that merely use the word, like "Intermittent loss of sent emails", are kept.
- **Groups:** GitBugs lists pairs (report → the report it duplicates). Reports that point to the same original form one group (one `bug_id`). The original is included when it is in the dataset and human-written.
- **Every human-written group is used** (539 Firefox + 506 Thunderbird), with at most 10 reports per group. The largest group has 44 reports and would otherwise give about 950 training pairs on its own. 33 groups were capped.
- **Distractors:** human-written FIXED bugs with no duplicates, one per duplicate group (1,045), as single-report bugs.
- **Group sizes:** 2 → 532, 3 → 241, 4 → 105, 5 → 41, 6 → 34, 7 → 21, 8 → 17, 9 → 13, 10 → 41.
- `bug_id` is `<project>-group-<id>` or `<project>-single-<id>`. Extra fields (`source`, `project`, `issue_id`, `resolution`) are ignored by Stage 2.

**About `structured`:** it was **not** produced by Stage 1B. It was filled by a simple parser of Bugzilla's report form:
- `what_happened` = summary + "Actual results"
- `steps` = "Steps to reproduce" (present for 66% of reports)
- `location` = empty

Mention this when presenting. For a closer match to real use, run the `report` texts through Stage 1B and replace `structured`.

Splits are made by bug group (Stage 2's `split_by_bug`):
- train: 3,137 reports, 4,238 duplicate pairs
- validation: 660 reports
- test: 674 reports, 314 bugs

First baseline results (TF-IDF, test split):

| Metric | Value |
|---|---|
| Recall@1 | 0.571 |
| Recall@5 | 0.803 |
| Recall@10 | 0.884 |
| Recall@20 | 0.926 |
| Pairwise precision / recall / F1 (cosine threshold 0.131, chosen on validation) | 0.428 / 0.358 / 0.390 |
| Wrong merges / missed merges (pairs) | 469 / 630 |

Run with:

```
python -m stage2a_embedder.train --model baseline    --data data/gitbugs_human_duplicates.jsonl
python -m stage2a_embedder.train --model transformer --data data/gitbugs_human_duplicates.jsonl --epochs 0 --save-as bge_base_pretrained
python -m stage2a_embedder.train --model transformer --data data/gitbugs_human_duplicates.jsonl --save-as bge_base_finetuned
python compare_models.py
```

Note: `evaluate_merging.py` calls the LLM for candidate pairs, so on this file it makes many more calls than on the starter data.
