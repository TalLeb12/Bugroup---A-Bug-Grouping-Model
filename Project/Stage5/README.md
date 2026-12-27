# Bugroup – Stage 5: Urgency

The last stage. Takes Stage 4's list (root causes and bugs with severity) and works out **how urgent** each bug and each root cause is. It combines severity with how many players reported it, then sorts everything **most urgent first**. This is the final output for developers: root-cause hypotheses ranked by urgency, each with its bugs.

```
per bug:          Urgency = α·S + β·log2(1 + N)        S = severity, 1 (LOW) … 4 (VERY HIGH)
                                                        N = number of reports
per root cause:   Σ Urgency(bug)   over the bugs under it   (or mean / weighted mean, see below)
baseline:         COUNT × SEVERITY = N · S
levels:           LOW / MEDIUM / HIGH
```

This is the formula from slide 16. `log2(1 + N)` means the 2nd report adds more than the 100th: a bug reported 100 times is more urgent than one reported once, but not 100 times more.

**Report counts come in only here.** Stage 4's severity is about how bad a bug is, so a root cause's severity is the plain average of its bugs' severities. How many players hit a bug is about urgency, so it is used only in this stage.

## Project layout

```
Project/
├── Stage1/ … Stage4/
└── Stage5/
    ├── config.py                  ← every setting (α, β, aggregation, levels) in one place
    ├── stage5_urgency.py          ← run this on Stage 4's list
    ├── urgency/
    │   ├── formula.py                the formulas: bug, root cause, baseline, levels
    │   ├── inputs.py                 find Stage 4's output
    │   ├── settings.py               calibrated values if they exist, otherwise config.py
    │   ├── rankings.py               load the raters' manual rankings
    │   ├── metrics.py                Spearman, agreement between raters
    │   ├── calibrate.py              pick α, β, the aggregation and the levels; test; save
    │   └── export_for_rating.py      write the current list as files for the raters
    └── data/
        └── rankings/                 manual rankings (simulated starter files included)
```

## 1. What to install

Reuse your environment from the other stages, or `pip install -r requirements.txt` (pandas, scipy). No model or GPU is needed.

## 2. Run it

All commands are run **from the `Stage5` folder**.

```bash
# The final list (finds Stage4/results/severity.json on its own)
python stage5_urgency.py

# Calibration (slide 16), once you have manual rankings:
python -m urgency.export_for_rating     # 1. write the list for the raters
                                        # 2. the 3 raters fill in their columns
python -m urgency.calibrate             # 3. pick α, β, aggregation, levels → saved_models/calibration.json
python stage5_urgency.py                # 4. now uses the calibrated values
```

Until you calibrate, it uses α = 2, β = 1 and the sum (the starting point in the presentation), and levels are relative. It always prints which values it used.

**How it finds its input:** it reads `../Stage4/results/severity.json`. If that file is missing, it searches the folders next to Stage 5 for a Stage 4 output and takes the newest. Use `--input` to choose a file yourself.

**Output**, in the terminal and saved as `results/urgency.json` and `results/urgency.md` (readable):

1. **Every root cause**, most urgent first, each with **all its bugs underneath** (sorted by urgency), and its urgency score and level, severity from Stage 4, bug and report counts, and confidence. A root cause with one bug is marked *only one bug so far*.
2. **Unknown root cause**: bugs that Stage 3 could not link, sorted by urgency.
3. **All bugs by urgency** as one flat table (in `urgency.md` and `urgency.json` → `bugs`).

Every bug and root cause also gets `baseline_score` (COUNT × SEVERITY), so you can compare the two orders.

## 3. What the numbers mean

`calibrate.py` follows slide 16:

- **Spearman** (−1 to 1) measures how well an order matches the raters' order, using their average rank. 1 means the same order.
- **α and β** are chosen on validation as the values whose order agrees best with the raters. Only the ratio α/β changes the order, so β stays 1 and α is tried from `ALPHA_GRID`. Higher α means severity matters more than the count.
- **Root causes:** the sum, the mean and the mean weighted by report count are compared on validation, as the presentation asks, because a sum rewards many minor bugs. The best is chosen.
- **Levels:** if the raters also gave each item a level, the LOW/MEDIUM/HIGH thresholds that match their levels best are chosen on validation, and the agreement is checked on test.
- **TEST** shows the calibrated formula against the starting formula (α = 2, β = 1) and the **COUNT × SEVERITY baseline**, plus **how well the raters agree with each other** (mean Spearman between every two raters). If raters disagree a lot, no formula can match "the" ranking well, so read the formula's score next to this one.

## 4. Manual rankings: what the raters do

`python -m urgency.export_for_rating` writes two files in `data/rankings/`, in random order (so the raters are not led by the system's order):

- `bugs_<game>.csv`: one row per bug, with its title, severity and report count
- `root_causes_<game>.csv`: one row per root cause with 2+ bugs, with its bugs written as `severity:reports` joined by `|` (e.g. `very_high:9|low:3`), plus their titles

Every rater has two columns, `rank_<name>` and `level_<name>` (names from `RATERS` in `config.py`):

- **rank**: 1 = most urgent, 2 = next, and so on. Every row gets a different number.
- **level**: `low`, `medium` or `high` (optional, needed for the level thresholds)

Rules for the raters: each one fills in **only their own columns, without looking at the others**, because otherwise the agreement measure means nothing. Rank by "what would I fix first", using the title, the severity and the report count. Rows with an empty rank are skipped, so you can rate a part of the list.

The `split` column can be left empty. Items are then divided at random into validation (calibration) and test (checking). You can also write `validation` or `test` yourself. More rated items give steadier numbers; aim for at least 40 bugs and 15 root causes.

**About the starter files:** `bugs_starter_simulated.csv` and `root_causes_starter_simulated.csv` are **simulated, not real people**. They were generated from a hidden formula plus noise, so you can try `calibrate` right away. Their results mean nothing. As soon as a real ranked file exists, calibration ignores them.

## 5. Where to change things

| I want to… | Edit |
|---|---|
| change α, β without calibrating | `config.py` → `ALPHA`, `BETA` (and delete `saved_models/calibration.json`) |
| sum / mean / weighted mean for root causes | `config.py` → `RC_AGGREGATION` (calibration picks it if root causes are ranked) |
| how many items are HIGH / MEDIUM before calibration | `config.py` → `HIGH_SHARE`, `MEDIUM_SHARE` |
| the α values tried | `config.py` → `ALPHA_GRID` |
| the raters' names | `config.py` → `RATERS` |
| where Stage 4's output is looked for | `config.py` → `STAGE4_RESULTS` |
| change the formula itself | `urgency/formula.py` |

## 5. Testing the formula on real Mozilla bugs (midterm slide 16)

Until the raters rank game bugs, the formula is tested on 19,133 fixed Mozilla bugs from the
Eclipse & Mozilla dataset (Lamkanfi et al., MSR 2013), the same download Stage 4 uses.
Truth is the priority developers set (P1 to P5); S = severity 1 to 4; N = 1 + people on the CC list.

```bash
# once: build the data (already included as data/mozilla/mozilla_urgency.csv)
python tools/convert_lamkanfi_urgency.py <dataset>/v02/mozilla data/mozilla/mozilla_urgency.csv

# the test: split 13,393 / 2,870 / 2,870, α and β on train, levels on validation, scores on test
python -m urgency.evaluate_mozilla

# optional, needs internet: modern Firefox priority against severity (about 0)
python tools/check_modern_firefox.py
```

Expected test results: baseline N × S 0.135, proposal weights (α = 2, β = 1) 0.303,
calibrated (α = 2, β = 0) 0.373. The calibrated β is 0 because the CC list carries almost no
signal about urgency. This test does not change the pipeline: `stage5_urgency.py` keeps
α = 2, β = 1 until real player report counts can be used for calibration.
