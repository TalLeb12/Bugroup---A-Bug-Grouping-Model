# Bugroup – Stage 3: Synthetic data for Root Cause hypotheses

Stage 3 links different bugs to a shared **root cause**. Real labeled data for that barely exists, so this pipeline makes it. You write a free-text description of a game, an LLM works out what could go wrong in it (the root causes), then writes bugs that each cause would produce, as real players would report them. Every bug comes out labeled with its true root causes.

The proposal calls this "the synthetic game: planted faults give a known truth" (slide 14). It is for development and calibration. Final numbers come from real reports.

```
game description ──► step 1 LLM ──► root causes (10 per game)
  data/games/*.txt                       │
                                         ▼
                     step 2 LLM ──► bugs + player reports, three kinds:
                                      single      one root cause
                                      multi       two root causes together
                                      standalone  no root cause → Stage 3 should say Unknown
                                         │
                                         ▼
                     step 3 quality control ──► near-identical filter
                                                LLM check by a second model
                                                sample CSV for checking by hand
                                         │
                                         ▼
                     dataset.jsonl + root_causes.jsonl  (all games together)
```

## Project layout

```
Project/
├── Stage1/  Stage2/
└── Stage3/
    ├── config.py                  ← every setting (amounts, personas, models) in one place
    ├── stage3_synthetic/          ← the synthetic data pipeline
    │   ├── schema.py                 the JSON formats the LLM must follow (checked with pydantic)
    │   ├── prompts.py                the LLM instructions for every step – edit wording here
    │   ├── llm_clients.py            Ollama / Claude / OpenAI (as in Stages 1–2)
    │   ├── llm_json.py               ask for JSON, retry if broken
    │   ├── extract.py                step 1: description → root causes
    │   ├── generate.py               step 2: root causes → bugs with player reports
    │   ├── quality.py                step 3: filter, LLM check, review sample
    │   ├── dataset.py                combine all games into one dataset
    │   └── build.py                  runs everything
    └── data/
        ├── games/                    one .txt per game (3 examples included)
        └── synthetic/                everything the pipeline writes
```

## 1. What to install

Reuse your Stage 1/2 environment, or `pip install -r requirements.txt`. No GPU needed.

**Two LLMs** (proposal rule: *the model that generates the data is not the model evaluated on it*):

| Role | Default | Why |
|---|---|---|
| generator | `claude` (`claude-sonnet-5-5`) | writes the root causes and bugs; a strong model writes more varied, realistic reports |
| checker | `ollama` (`qwen2.5:7b`) | checks every bug; a *different* model, because a model rarely catches its own mistakes |

Set them up as in Stage 1: paste your key into `api_keys.env` in the Project folder, or keep Ollama running. Change them in `config.py` or with `--generator` / `--checker`. Later, Stage 3 itself should be evaluated with a model that is **not** the generator.

**Cost:** about 15 LLM calls to generate one game, plus about 60 for the check. With the default amounts, a game comes to roughly 60 bugs and 120 reports.

## 2. Run it

All commands are run **from the `Stage3` folder**.

```bash
# The whole pipeline, for every game in data/games/
python -m stage3_synthetic.build

# Recommended for a new game: step 1 only, read the root causes, then continue
python -m stage3_synthetic.build --game ember_hollow --stop-after root_causes
python -m stage3_synthetic.build --game ember_hollow

# Other options
python -m stage3_synthetic.build --generator ollama --checker claude
python -m stage3_synthetic.build --no-check            # skip the LLM check (fewer calls)
python -m stage3_synthetic.build --redo                # throw away a game's files and start over
python -m stage3_synthetic.build --combine-only        # only rebuild dataset.jsonl
```

**Every step is saved, and a new run continues where the last one stopped.** It skips the steps whose files already exist, so:
- To change the root causes by hand, edit `root_causes.json` and delete `generated_bugs.jsonl`, then run again. Only the bugs are regenerated.
- If a run stops in the middle of the check, it picks up from the last checked bug.

**To add a game:** write a new `data/games/<name>.txt` and run again. Finished games are skipped. Describe the game freely (genre, platforms, modes, places, systems such as saving, online play and audio). The more concrete the places and features, the more concrete the bugs.

## 3. What comes out

Per game, in `data/synthetic/<game>/`:

| File | What it is |
|---|---|
| `root_causes.json` | step 1: the planted root causes |
| `generated_bugs.jsonl` | step 2: every generated bug, before quality control |
| `generation_failures.jsonl` | batches the LLM got wrong (broken JSON, bad labels), if any |
| `quality_checks.jsonl` | step 3: the checker's answer for every bug |
| `dropped_bugs.jsonl` | bugs removed by quality control, and why |
| `review_sample.csv` | 20 random bugs, one row per report, to check by hand (opens in Excel) |
| `bugs.jsonl` | **the final bugs of this game** |

All games together, in `data/synthetic/`:

- **`dataset.jsonl`**: one bug per line, in the same shape as a Stage 2 bug, plus the labels:
  ```json
  {"game": "ember_hollow", "bug_id": "ember_hollow-B014", "kind": "multi",
   "title": "Boss music cuts out during phase 2 in the Ember Mines arena",
   "location": "Ember Mines, final boss arena",
   "root_causes": ["ember_hollow-RC03", "ember_hollow-RC07"],
   "evidence": "how the causes lead to this bug",
   "report_count": 2,
   "reports": [{"report": "player's words", "persona": "...", "structured": {Stage 1B format}}],
   "quality_check": {"reason": "...", "cause_fits": true, ...}}
  ```
  *(the values above are made up to show the shape)*
- **`root_causes.jsonl`**: every root cause with its `game` and `bug_count`

**No train / validation / test split is made here.** Stage 3 is trained for **one game at a time** (the game you get reports about), and works as a classifier: that game's root causes become Stage 3's **catalog** (the list it classifies bugs into), and it splits the game's bugs **by bug** itself when you train it (`python -m root_cause.train --game <game>` in `Stage3/`). Every root cause has bugs in train, validation and test, and the test bugs are never shown to the LLM as examples. So:
- **One game is enough**: generate the game you get reports about. More games are only useful if you work on several.
- **Give each root cause enough bugs**: Stage 3 needs at least 3 single-cause bugs per root cause to put one in validation and one in test. With `BUGS_PER_ROOT_CAUSE = 10` in `config.py`, test gets 2 bugs per root cause, which steadies the scores and lets the pairwise score work. Build that game again with `--redo`.

The summary at the end warns if a game has too few root causes, or no standalone bugs.

**Reading the labels for Stage 3 evaluation** (slide 14): two bugs share a root cause if their `root_causes` lists have at least one id in common. A `standalone` bug has `root_causes: []`, and the right Stage 3 answer for it is **Unknown**.

## 4. Quality control (proposal, slide 18)

| Risk | What the pipeline does |
|---|---|
| **Style bias**: the model learns the LLM's writing style instead of the bug | every report gets a random player voice from `PERSONAS` in `config.py`; reports may not copy each other |
| **Leaking the answer**: a report names the cause ("memory leak") | the prompt forbids it, and the checker drops reports that do |
| **Wrong labels** | the checker drops bugs the labeled cause could not produce; bad ids are dropped while generating. Standalone bugs are the exception: with broad root causes the checker can always imagine one that *might* explain a one-off bug, so for them only the reports are checked (look at them in `review_sample.csv`) |
| **Near-identical bugs** | TF-IDF filter: a report more similar than `NEAR_DUPLICATE_THRESHOLD` to another bug's report drops that bug |
| **Data leakage** | Stage 3 splits each game by bug, so the test bugs never appear in the training examples |
| **Self-evaluation** | generator ≠ checker by default, and you evaluate Stage 3 with a third model |
| **Things a machine misses** | `review_sample.csv`: fill the last column by hand and report the share marked OK |

## 5. Where to change things

| I want to… | Edit |
|---|---|
| more / fewer root causes or bugs | `config.py` → `ROOT_CAUSES_PER_GAME`, `BUGS_PER_ROOT_CAUSE`, `MULTI_CAUSE_BUGS`, `STANDALONE_BUGS` |
| more / fewer reports per bug | `config.py` → `REPORTS_PER_BUG` |
| different player voices | `config.py` → `PERSONAS` |
| change the generator / checker | `config.py` → `GENERATOR_BACKEND`, `CHECKER_BACKEND`, `LLM_MODELS` |
| a stricter / looser near-identical filter | `config.py` → `NEAR_DUPLICATE_THRESHOLD` |
| change the LLM instructions | `stage3_synthetic/prompts.py` |
| add a field to the bugs | `stage3_synthetic/schema.py` (+ `generate.py`) |
