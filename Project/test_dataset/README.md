# End-to-end test set

200 Minecraft: Java Edition player reports, each with the right answer for every stage, to test
the whole pipeline at once. No report here is ever used to train anything.

## Build it (once)

```bash
cd test_dataset
python collect_test_data.py      # downloads from Mojira, about 20 to 40 minutes
python build_test_set.py         # writes the files below (uses an LLM to write the root causes)
```

`build_test_set.py --no-llm` writes the root causes from the bug titles instead (quicker, less clear).
Build Stage 1's Minecraft dataset **after** this: it then leaves out every report that is in the test set.

## Run the test

From the project folder:

```bash
python evaluate_all.py                    # all five stages, then the scores
python evaluate_all.py --backend claude   # another LLM for stages 1 to 3
python evaluate_all.py --stage3-zero-shot # Stage 3 untrained, into the test set's own root causes
```

Each run gets its own folder in `runs/` with every stage's output and log; your normal results are not
touched. Read `runs/<date_time>/evaluation.md`. To score an earlier run again:
`python evaluate_all.py --score-only test_dataset/runs/<date_time>`.

To see two runs side by side (for example before and after retraining a stage):
`python evaluate_all.py --compare <run_A> <run_B>`, with the folder names under `test_dataset/runs`.
It writes `runs/compare_<run_A>_vs_<run_B>.md`, and warns if the two runs used different test sets.

Stage 3 uses the classifier trained on the synthetic Minecraft data (`Stage3/saved_models/minecraft-<backend>`),
with its own root causes. Their names are not the test's, so Stage 3 is scored on pairs: do bugs that Mojang
linked end up under one root cause, and do unrelated bugs stay apart. The report also shows how many causes were
used and how big the biggest is (if one cause holds almost every bug, the pair scores mean little).

## What is in it

| | Reports | From |
|---|---|---|
| valid bugs | 120 | Mojira bugs (Fixed or confirmed). About 25 bugs come with 2 to 4 reports: the bug and its tickets resolved **Duplicate**, written by other players. Stage 2 should merge those. |
| spam | 40 | feedback.minecraft.net suggestions and opinions (Mojira Invalid / Works As Intended tickets are written as bug reports, so they are not used) |
| missing info | 40 | 30 Mojira Incomplete, 10 titles only of real bugs |

| File | What |
|---|---|
| `test_reports.csv` | the 200 reports (shuffled) with their right answers: `label`, `bug`, `root_cause` |
| `truth_bugs.csv` | every bug: Mojang Priority, severity, votes, urgency rank |
| `root_cause_pairs.csv` | pairs of bugs: `connected` = 1 (same root cause) or 0 (clearly unrelated) |
| `root_causes_catalog.json` | the root causes Stage 3 classifies into |
| `TEST_SET.md` | the counts |

## Where the right answers come from

| Stage | Right answer |
|---|---|
| 1 Triage | Mojang's resolution of each ticket; spam = feedback.minecraft.net posts |
| 2 Merging | a bug and its Duplicate tickets are one bug |
| 3 Root causes | Mojira moderators link different bugs as "relates to". A group of 4 or more linked bugs in the same category is one root cause. Two of its bugs describe it in the catalog (they are not in the test); the test checks that the pipeline puts the others under the same root cause. A few groups are only in the catalog, as wrong answers to choose from. |
| 4 Severity | Mojang Priority: Very Important = VERY HIGH, Important = HIGH, Normal = MEDIUM, Low = LOW |
| 5 Urgency | Mojang's order: priority, then votes |

**Check by hand once (about 15 minutes):** read `root_causes_catalog.json`. A "relates to" group is usually
one fault, but not always. If a root cause looks like a grab bag, delete it from the catalog and its pairs
from `root_cause_pairs.csv`.

Only bugs with a Mojang Priority count for Stages 4 and 5 (Mojang sets it on some confirmed bugs).
