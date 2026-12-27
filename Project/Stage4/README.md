# Bugroup – Stage 4: Severity

Takes Stage 3's root-cause list and returns **the same list with a severity**:

- **every bug** gets **LOW**, **MEDIUM**, **HIGH** or **VERY HIGH**, with a confidence
- **every root cause** gets the average severity of the bugs under it. Report counts play no part here: they measure how urgent a bug is, not how severe, so they're used only in Stage 5 (urgency)

```
bug ──► set by hand? ──yes──────────────────────────────► kept as is
          │ no
          ▼
     classifier ──► level + confidence ──(game rules, if on)──► severity
                                      ──confidence < 0.5──────► marked "uncertain"

root cause:  score = average of S over its bugs      S: LOW 1 · MEDIUM 2 · HIGH 3 · VERY HIGH 4
             severity = the level nearest to the score
```

Severity exists only here. Stages 1–3 don't compute or store it.

## Project layout

```
Project/
├── Stage1/  Stage2/  Stage3/  Stage3_SyntheticData/
└── Stage4/
    ├── config.py                  ← every setting (levels, mapping, models, rules) in one place
    ├── stage4_severity.py         ← run this on Stage 3's list
    ├── severity/
    │   ├── data.py                   load every CSV in the data folder, map labels, split 70/15/15
    │   ├── inputs.py                 find Stage 3's list + the Stage 2 reports behind it
    │   ├── base.py                   the interface every classifier follows
    │   ├── rules.py                  hand-written keyword rule (baseline, slide 20)
    │   ├── tfidf.py                  TF-IDF + Logistic Regression (fast, no GPU)
    │   ├── transformer.py            fine-tuned RoBERTa (proposed method), as in Stage 1A
    │   ├── game_rules.py             "a crash is at least HIGH" – tested, not assumed
    │   ├── metrics.py                Macro-F1, confusion matrix
    │   └── train.py                  train + evaluate + save
    └── data/
        ├── severity/                 ← training data: every .csv here is used
        │   └── starter_game_reports.csv   180 game reports, 45 per level
        └── severity_overrides.csv    severities you set by hand (bug_id,severity)
```

## 1. What to install

Reuse your Stage 1 environment, or `pip install -r requirements.txt`. No LLM is needed in this stage. `torch` and `transformers` are only needed for the transformer model.

## 2. Run it

All commands are run **from the `Stage4` folder**.

```bash
# Train and evaluate (prints validation + TEST scores, saves to saved_models/)
python -m severity.train --model tfidf
python -m severity.train --model transformer         # downloads roberta-base the first time
python -m severity.train --model rules               # the baseline, nothing to train

# Run on Stage 3's list (finds Stage3/results/root_causes.json on its own)
python stage4_severity.py
python stage4_severity.py --classifier saved_models/transformer
```

**How it finds its input:** it reads `../Stage3/results/root_causes.json`. If that file is missing, it searches the folders next to Stage 4 for a Stage 3 output and takes the newest. The classifier reads what the players wrote, and those texts come from the Stage 2 file that Stage 3 was run on (Stage 3 records which one). Use `--input` / `--stage2` to choose the files yourself.

**Output**, in the terminal and saved as `results/severity.json` (input for Stage 5) and `results/severity.md` (readable). It is the same list as Stage 3, in the same order, plus:

| On | Fields |
|---|---|
| every bug | `severity`, `severity_confidence`, `severity_source` (classifier / game rule / given), `uncertain` |
| every root cause | `severity`, `severity_score` (1.00–4.00), `highest_bug_severity`, `uncertain_bugs` |

`highest_bug_severity` is there because an average can hide one VERY HIGH bug among many LOW ones.

**Correcting a severity:** add a line to `data/severity_overrides.csv`, for example `BUG-0007,very_high`, and run again. The proposal says "if a bug already has a severity, we keep it", so these are never changed by the classifier, and they appear as *set by hand*. A `severity` field on a bug in Stage 2's `bugs.json` is kept the same way.

## 3. What the numbers mean

`train.py` prints, for validation and TEST:

- **Macro-F1:** F1 averaged over the 4 levels equally.
- **2+ levels off:** how often a LOW bug is called HIGH, or the other way around. This is the worst kind of mistake.
- **Confusion matrix:** which levels get mixed up. Neighbours (MEDIUM/HIGH) are expected; corners are not.
- **The rules baseline** on the same test set, so you see whether the trained model beats it (slide 20).
- **Game rules with and without:** Macro-F1 with the rules from `GAME_RULES` on top. The proposal says rules like "a crash is at least HIGH" are *tested, not assumed*. If they help on validation, set `USE_GAME_RULES = True` in `config.py`.
- **Uncertain share:** how many validation reports fall below `CONFIDENCE_THRESHOLD`. Tune it in `config.py`.

## 4. Training data: the data folder

**Every `.csv` file in `data/severity/` is used for training.** To train on more data, drop files there and run `train` again. You can also point at another file or folder with `--data`.

Each file needs two columns (names are not case-sensitive):

| Column | Accepted names | Values |
|---|---|---|
| text | `text`, or `summary` and/or `description` (joined) | the report |
| severity | `severity`, `label` or `bug_severity` | our levels: `low`, `medium`, `high`, `very_high` (or `Very High`) **or** Bugzilla's: `blocker`, `critical`, `major`, `normal`, `minor`, `trivial` |

Bugzilla labels are mapped as in the proposal: blocker, critical → VERY HIGH · major → HIGH · normal → MEDIUM · minor, trivial → LOW. Other labels (for example `enhancement`) are skipped, and `train` prints how many rows were skipped per file. So an export of **Eclipse & Mozilla Defect Tracking** or **BugsRepo** (slide 15) can go into the folder as it is, as long as it has those columns.

Bugzilla dumps are huge and mostly `normal`. At most `MAX_ROWS_PER_LEVEL` rows per level are kept (5,000 by default), so the model doesn't just learn "always MEDIUM" and training stays fast.

**Testing on your own game** (proposal: "hand-label a sample of game reports and test the mapping on it"): put hand-labeled reports in a CSV *outside* the training folder, then run:
`python -m severity.train --model transformer --eval-data data/game_sample.csv`
It is used only for testing, never for training.

**About the starter data:** like the starter data in the other stages, `starter_game_reports.csv` was **written by an AI**, to get you started. Scores on it show the code works, not how good the model really is. Labeling rules used:
- **VERY HIGH:** the game or a player's data is lost. Crash on launch or everywhere, a lost or corrupted save, the main story blocked with no way around it, or money charged wrongly.
- **HIGH:** a major feature is broken, but the game goes on. A crash in one place, a side quest that can't be finished, frequent disconnects, or a severe frame-rate drop.
- **MEDIUM:** something works wrong, but it's playable. Wrong numbers, AI glitches, missing sounds in one place, UI covering information.
- **LOW:** cosmetic. Typos, flickering textures, clipping, small UI misalignment.

## 5. Where to change things

| I want to… | Edit |
|---|---|
| train on more / other data | drop CSVs in `data/severity/` (or `--data`) |
| change the Bugzilla mapping | `config.py` → `BUGZILLA_MAPPING` |
| change the transformer | `config.py` → `TRANSFORMER_NAME` |
| turn on / change the game rules | `config.py` → `USE_GAME_RULES`, `GAME_RULES` |
| change the baseline's keywords | `severity/rules.py` → `KEYWORDS` |
| mark more / fewer bugs uncertain | `config.py` → `CONFIDENCE_THRESHOLD` |
| fix one bug's severity | `data/severity_overrides.csv` |
| change how a root cause's severity is computed | `stage4_severity.py` → `root_cause_severity` |
