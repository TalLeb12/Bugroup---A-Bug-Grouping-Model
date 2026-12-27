# Bugroup – the whole pipeline

Turns free-text player bug reports into a **prioritized list of root causes**: which underlying problems to fix first, which bugs belong to each, how severe they are, and how many players hit them.

```
report.txt ──► 1 Triage ──► 2 Bug merging ──► 3 Root causes ──► 4 Severity ──► 5 Urgency ──► final list
               spam?         same bug in       which bugs         LOW …           severity ×
               too vague?    other words?      share a cause?     VERY HIGH       report count
```

| Stage | What it does | Output |
|---|---|---|
| **1 · Triage** | Each report is **accepted** (a valid bug, turned into a fixed JSON form), **rejected** (spam) or sent to **review** (too vague, or the system is unsure) | `Stage1/results/triage_results.json` |
| **2 · Bug merging** | Reports that describe exactly the same bug in different words become one bug with a report count | `Stage2/results/bugs.json` |
| **3 · Root causes** | Different bugs that point to the same underlying problem are linked under one root cause, with a confidence level and evidence. A bug without enough information is **Unknown** | `Stage3/results/root_causes.json` |
| **4 · Severity** | Every bug gets **LOW / MEDIUM / HIGH / VERY HIGH**; every root cause gets the average of its bugs | `Stage4/results/severity.json` |
| **5 · Urgency** | Urgency = α·severity + β·log2(1 + reports), per bug and per root cause. Everything is sorted most urgent first | `Stage5/results/urgency.json` and **`urgency.md`** |

Each stage also works on its own and has its own README with the details. This file is about running them together.

---

## 1. The Project folder

```
Project/
├── Stage1/                  Triage
├── Stage2/                  Bug merging
├── Stage3/                  Root causes
├── Stage3_SyntheticData/    makes the training data for Stage 3
├── Stage4/                  Severity
├── Stage5/                  Urgency
├── run_pipeline.py          ← runs report.txt through all five stages
├── pipeline_ui.py           ← the same, in the browser
├── report.txt               ← your reports, one per line
├── api_keys.env             ← your Claude / OpenAI keys (keep private)
└── README.md                ← this file
```

Keep the folder names as they are: each stage finds the previous stage's output by looking in the folder next to it.

---

## 2. Install (once)

**Python 3.10 or newer.** In the `Project` folder:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate          Mac/Linux:  source .venv/bin/activate

# PyTorch with GPU support: pick your CUDA version at https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -r Stage1/requirements.txt -r Stage2/requirements.txt -r Stage3/requirements.txt -r Stage3_SyntheticData/requirements.txt -r Stage4/requirements.txt -r Stage5/requirements.txt
pip install streamlit          # only for the browser interface
```

**An LLM.** Stages 1, 2 and 3 use one. Pick at least one:

| Option | Setup |
|---|---|
| **Ollama** (local, free, the default) | Install from https://ollama.com, then `ollama pull qwen2.5:7b`. Keep Ollama running. No key needed. |
| **Claude** | Get an API key at https://console.anthropic.com and paste it into **`api_keys.env`** |
| **OpenAI** | Get an API key at https://platform.openai.com and paste it into **`api_keys.env`** |

**API keys go in `api_keys.env`**, in the `Project` folder next to `run_pipeline.py`. Open it in any text editor and paste each key after the `=`, for example `ANTHROPIC_API_KEY=sk-ant-...`. Every stage reads it: the pipeline, the browser interface, and a single stage run by hand. A key set as an environment variable still works, and wins if both are set.

**Keep `api_keys.env` private:** don't share it, send it, or upload it to GitHub, because anyone with the key can use your account. If you hand in the project, empty the file first.

---|---|
| **Ollama** (local, free, the default) | Install from https://ollama.com, then `ollama pull qwen2.5:7b`. Keep Ollama running. |
| **Claude** | Get an API key at https://console.anthropic.com, then set `ANTHROPIC_API_KEY` |
| **OpenAI** | Get an API key at https://platform.openai.com, then set `OPENAI_API_KEY` |

Setting a key in Windows PowerShell: `$env:ANTHROPIC_API_KEY="sk-..."`. On Mac/Linux: `export ANTHROPIC_API_KEY=sk-...`

---

## 3. Train the models (once)

The pipeline uses trained models from every stage. Do this once (and again whenever you change the training data).

**The quick ones (stages 1, 2 and 4)** take seconds and need no LLM:

```bash
python run_pipeline.py --setup
```

This trains the fast models. For better results, also train the stronger ones in each stage's folder (they need a GPU). The pipeline automatically uses the strongest model it finds:

```bash
cd Stage1;  python -m stage1a_classifier.train --model transformer;  cd ..
cd Stage2;  python -m stage2a_embedder.train --model transformer;    cd ..
cd Stage4;  python -m severity.train --model transformer;            cd ..
```

**Stage 3 is trained for one game: the game your reports are about.** It needs synthetic data for that game first:

1. Describe your game in a text file: `Stage3_SyntheticData/data/games/<my_game>.txt` (genre, modes, places, systems such as saving, online play and audio). The more concrete, the better.
2. Generate its data (an LLM writes root causes and bugs for it):
   ```bash
   cd Stage3_SyntheticData
   python -m stage3_synthetic.build --game <my_game> --stop-after root_causes   # read root_causes.json first
   python -m stage3_synthetic.build --game <my_game>
   cd ..
   ```
   Tip: set `ROOT_CAUSES_PER_GAME = 20` in `Stage3_SyntheticData/config.py` for steadier Stage 3 scores.
3. Train Stage 3 on it:
   ```bash
   cd Stage3
   python -m root_cause.train --game <my_game>
   cd ..
   ```

**Stage 5 (optional): calibration.** Stage 5 works right away with α = 2 and β = 1. To fit α and β to your team's judgement, export the list after a first run, have 3 people rank it, and calibrate. See `Stage5/README.md`, section 4.

**Check that everything is ready:**

```bash
python run_pipeline.py --check --game <my_game>
```

Every line should have a ✓. A ✗ comes with the exact command that fixes it.

---

## 4. Run the pipeline

Write your reports in `report.txt`, one per line, then choose the terminal or the browser.

### In the terminal

```bash
python run_pipeline.py --game <my_game>
```

You'll see:

1. **Checks:** everything is ready.
2. **One line per stage**, as it finishes. For example: `[2/5] Bug merging ✓ 10 reports -> 7 bugs (3 merged)`.
3. **Stage 1:** every report and its decision (✓ accepted, ✗ rejected, ? review).
4. **Stage 2:** the bugs and how many reports each has.
5. **The final list:** every root cause, most urgent first, with all its bugs underneath (urgency, severity, report counts). Last comes the **Unknown root cause** group.

| Option | What it does |
|---|---|
| `--game <name>` | the game Stage 3 was trained for (not needed if only one game is trained) |
| `--backend ollama / claude / openai` | the LLM for stages 1–3 (default: each stage's `config.py`). Stage 3 must have been trained with the same one |
| `--file other.txt` | use another file instead of `report.txt` |
| `--keep` | add the reports to the existing bugs and root causes. By default each run starts fresh, so you see only this file's results |
| `--verbose` | show everything each stage prints |
| `--check` | only check that everything is ready |
| `--setup` | train the quick models that are missing |
| `--ui` | open the browser interface |

### In the browser

```bash
python run_pipeline.py --ui          # or: streamlit run pipeline_ui.py
```

A page opens in your browser:

- **Sidebar:** choose the game and the LLM, and whether to add to existing results. *Setup check* shows the same checks as `--check` and can train the quick models.
- **Reports:** edit them in the text box or upload a `.txt` file. They are saved to `report.txt` when you run.
- **▶ Run pipeline:** each stage appears as it runs. Click one to see what it prints.
- **Results:** totals at the top, then tabs. **⭐ Final list** shows every root cause by urgency as a card, with coloured badges and all its bugs underneath, then the Unknown group. Each stage also has its own tab (triage decisions, merged bugs with their reports, root causes with evidence, severity, urgency).

---

## 5. Where the results are

The pipeline adds nothing to the `Project` folder. Every stage saves its own results in its own `results/` folder, exactly as when you run it by hand:

| File | What's in it |
|---|---|
| `Stage1/results/triage_results.json` | every report with its decision and structured form |
| `Stage2/results/bugs.json` | the bugs, each with its reports |
| `Stage3/results/root_causes.json` / `.md` | root causes and their bugs, with evidence |
| `Stage4/results/severity.json` / `.md` | the same, with severity |
| `Stage5/results/urgency.json` / **`urgency.md`** | **the final list**: open `urgency.md` in any Markdown viewer (VS Code, GitHub) |

**Reading the final list** (the same in the terminal, in `urgency.md` and in the browser):

```
1. [HIGH 23.4] Audio streaming fails in large levels        ← a root cause, most urgent first
   severity HIGH · 3 bugs · 7 reports · confidence medium
      11.3  VERY HIGH  BUG-0002  No sound in level 3      4 rep.   ← every bug under it
       7.6  HIGH       BUG-0011  Music cuts out in forest  2 rep.
       …
2. [MEDIUM 9.0] Save slot handling  (only one bug so far)
      9.0  VERY HIGH  BUG-0003  Save is gone              1 rep.
…
?. Unknown root cause                                         ← bugs that could not be linked
      …
```
*(illustrative values)*

- **Every root cause** is listed, most urgent first, with **all its bugs underneath** (also sorted by urgency) and its severity, bug count, report count and confidence.
- **"Only one bug so far"** marks a root cause proposed for one bug that no other bug shares yet. A later bug may join it.
- **Unknown root cause** comes last: bugs whose reports said too little to link them to a cause, still ranked by urgency.
- A bug can appear under **more than one** root cause, because a bug can have several causes.
- Root causes are hypotheses with a confidence level, not proofs. Approve or reject them before acting.
- **Uncertain severities** (marked in Stage 4) are worth a look. Correct one by adding `BUG-0007,very_high` to `Stage4/data/severity_overrides.csv` and running again.
- `urgency.md` ends with **all bugs in one table** by urgency.

---

## 6. When something goes wrong

| Problem | Fix |
|---|---|
| `'run_pipeline.py' is not recognized` | Start the command with `python`: `python run_pipeline.py` |
| `✗ LLM (ollama): Ollama is not running` | Open the Ollama app, or run `ollama serve` in another terminal |
| `✗ LLM (claude): no ANTHROPIC_API_KEY` | Paste your key into `api_keys.env` (same for OpenAI) |
| `✗ Stage 1 classifier` (or 2, 4) | `python run_pipeline.py --setup` |
| `✗ Stage 3 linker` | Train Stage 3 for your game (section 3) |
| `Stage 3 linker: several trained, choose one` | Add `--game <name>` (and `--backend` if needed) |
| `Stage N failed` | The last lines it printed are shown. Run that stage by hand in its folder for the full message (see its README) |
| `cd X && …` fails in PowerShell | Older PowerShell has no `&&`: run the commands one by one, or use `;` |
| `streamlit` not found | `pip install streamlit` |
| Slow stages 1–3 | They call the LLM once or more per report. A local 7B model takes a few seconds per call; Claude Haiku is faster |

---

## 7. Where to change things

Every stage keeps all its settings in its own `config.py` (models, thresholds, the LLM), with comments. The most common changes:

| I want to… | Where |
|---|---|
| use another LLM by default | `LLM_BACKEND` in `Stage1/`, `Stage2/` and `Stage3/config.py` (or `--backend`) |
| send more / fewer reports to review | `Stage1/config.py` → `CONFIDENCE_THRESHOLD` |
| merge bugs more / less easily | `Stage2/config.py` → `MERGE_METHOD`, `CANDIDATE_K` |
| fewer, bigger root causes (or more, smaller ones) | `Stage3/config.py` → `ROOT_CAUSE_GRANULARITY` (`"broad"` / `"strict"`), `MAX_HYPOTHESES` |
| train severity on more data | drop CSVs into `Stage4/data/severity/`, then train again |
| weigh severity vs. report count differently | `Stage5/config.py` → `ALPHA`, `BETA`, or calibrate |

---

## About the starter data

Every stage comes with small starter datasets so it runs from day one. They were **written by an AI** (Stage 5's rankings are **simulated**), so scores on them show that the code works, not how good the models really are. The proposal's final numbers come from real, hand-labeled player reports. Each stage's README explains how to add your own data.
