# Bugroup Stage 1: Triage

Takes a free-text player report and decides: **accepted** (valid bug, with a structured JSON form), **rejected** (spam), or **review** (missing info, or the system is unsure).

```
report ──► 1A classifier ──spam──────────────────────► rejected
                │        ──missing_info / unsure─────► review
                ▼ valid_bug
           1B simplifier ──too vague / broken JSON───► review
                │
                ▼
             accepted  + {steps, what_happened, location, frequency}
```

## Project layout

```
bugroup_stage1/
├── config.py                  ← every setting (paths, models, thresholds) in one place
├── stage1_triage.py           ← connects 1A and 1B: run this on reports
├── stage1a_classifier/        ← 1A: valid_bug / spam / missing_info
│   ├── data.py                   load the CSV, split 70/15/15
│   ├── base.py                   the interface every classifier follows
│   ├── baseline.py               TF-IDF + Logistic Regression (baseline)
│   ├── transformer.py            fine-tuned RoBERTa (proposed method)
│   ├── metrics.py                Macro-F1, spam Precision, confusion matrix
│   └── train.py                  train + evaluate + save
├── stage1b_simplifier/        ← 1B: free text → fixed JSON
│   ├── schema.py                 the JSON format (checked with pydantic)
│   ├── prompts.py                the LLM instructions, edit wording here
│   ├── llm_clients.py            Ollama / Claude / OpenAI, same interface
│   ├── simplifier.py             call LLM, parse JSON, retry if broken
│   └── evaluate.py               JSON validity + field accuracy
└── data/
    ├── starter_reports.csv       150 labeled reports (50 per class)
    └── simplifier_gold.jsonl     15 reports with hand-written correct JSON
```

## 1. What to install

**Python 3.10+**, then in the project folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate

# PyTorch with GPU support, pick your CUDA version at https://pytorch.org/get-started/locally/
# e.g.:
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

Check the GPU is visible: `python -c "import torch; print(torch.cuda.is_available())"` → should print `True`.

**For the simplifier, pick at least one:**

| Backend | What to do |
|---|---|
| `ollama` (local, free) | Install Ollama from https://ollama.com, then `ollama pull qwen2.5:7b`. Keep Ollama running. Needs ~8 GB RAM/VRAM. |
| `claude` | Get an API key from https://console.anthropic.com and paste it into `api_keys.env` in the Project folder |
| `openai` | Get an API key from https://platform.openai.com and paste it into `api_keys.env` in the Project folder |

Keys go in `api_keys.env` in the Project folder (next to the stage folders). Setting them as environment variables also works: Mac/Linux `export ANTHROPIC_API_KEY=sk-...`; Windows PowerShell `$env:ANTHROPIC_API_KEY="sk-..."`

## 2. Run it

All commands are run **from the `bugroup_stage1` folder**.

```bash
# 1A: train and evaluate (prints validation + TEST scores, saves to saved_models/)
python -m stage1a_classifier.train --model baseline
python -m stage1a_classifier.train --model transformer     # downloads roberta-base the first time

# 1B: evaluate the simplifier against the gold answers
python -m stage1b_simplifier.evaluate --backend ollama
python -m stage1b_simplifier.evaluate --backend claude

# Full Stage 1 on your own reports
python stage1_triage.py "When I open the map after saving the game crashes"
python stage1_triage.py --file reports.txt --classifier saved_models/transformer --backend claude
```

## 3. What the numbers mean

**1A**: *Macro-F1* averages F1 over the three classes equally. *Spam Precision* = of everything called spam, how much really was; low spam precision means real bugs are being thrown away, so this is the one to protect. The confusion matrix shows which classes get mixed up. Training also prints how many validation reports would go to review at the current `CONFIDENCE_THRESHOLD`; tune it in `config.py`.

**1B**: *JSON validity* = share of reports that came back in the correct format. *Field accuracy*: exact match for `missing_info` and `frequency`; word-overlap F1 for `steps`, `what_happened` and `location` (wording differs, so exact match would be too strict). *Faithfulness* (did the LLM invent anything?) is checked by hand: every output is saved to `results/simplifier_<backend>.jsonl`.

## 4. About the starter data (important)

`starter_reports.csv` and `simplifier_gold.jsonl` were written by an AI to get you started. They are **for development only**: scores on them show the code works, not how good the model really is (the proposal says final numbers come from real reports only). With 150 short examples, expect noisy scores: one example changes a test score by ~4%.

Labeling rules used in the starter set:
- **valid_bug**, says what went wrong, with enough context to look for it ("music cuts out in the main menu after 10 seconds")
- **missing_info**, describes a problem but is too vague to act on ("the game has problems", "audio problem")
- **spam**, anything that is not a bug report: ads, gibberish, opinions, praise, questions, feature requests

**To use your own pilot set:** make a CSV with `text,label` columns using the same three labels, then
`python -m stage1a_classifier.train --model transformer --data data/pilot_set.csv`.
For 1B, add lines to `simplifier_gold.jsonl` in the same format.

## 4b. The real-game dataset: Minecraft (Java Edition)

1,000 real reports, with a **fixed** 70 / 15 / 15 split saved in the file (700 / 150 / 150), so every model is trained and tested on the same reports.

| Label | How many | From |
|---|---|---|
| valid_bug | 500 | Mojira tickets resolved **Fixed** |
| spam | 250 | posts from **feedback.minecraft.net** (Mojang's suggestion site): ideas and opinions, never bug reports |
| missing_info | 250 | Mojira tickets resolved **Incomplete**, the feedback posts you ticked as vague complaints, and titles only of real Mojira bugs (62 ticked posts and titles together) |

Mojira tickets resolved **Invalid** or **Works As Intended** are not used for spam: they are written as bug reports, and the end-to-end test showed they taught the model to call good bug reports spam. The Mojira labels are Mojang's own resolutions, set by their moderators; the ticked feedback complaints and the title-only bugs are the labels we set ourselves. The split is stratified by label **and** source, so every part has the same mix.

Both sources are read through official public APIs (no account, no scraping): Mojira's search endpoint, and the Zendesk API behind feedback.minecraft.net. Only Java Edition or whole-game topics are used from the feedback site.

```bash
# 1. Download (needs internet, a few minutes each; can be stopped and run again)
python tools/collect_mojira.py
python tools/collect_feedback.py

# 2. Open data/minecraft/feedback_complaints_to_check.csv and put yes in the keep column
#    for 62+ vague "it's broken" posts (how: data/minecraft/HOW_TO_CHECK_COMPLAINTS.md).
#    Until there are enough, Mojira Incomplete tickets fill in.

# 3. Build the dataset: data/minecraft/minecraft_reports.csv and DATASET.md
python tools/build_minecraft_dataset.py

# 4. Train on it (saved separately, so the starter models stay)
python -m stage1a_classifier.train --model baseline --data data/minecraft/minecraft_reports.csv --save-as minecraft_baseline
python -m stage1a_classifier.train --model transformer --data data/minecraft/minecraft_reports.csv --save-as minecraft_transformer
python stage1_triage.py --classifier saved_models/minecraft_transformer "the piston eats my items"
```

A CSV with a `split` column (train / validation / test) is always split that way; without one, the random stratified split is used as before.

**Watch for shortcuts.** Mojira tickets often follow a template (Steps to Reproduce, Observed, Expected) and feedback posts read differently. A model can score well by learning the source instead of the label. Compare its errors per `source` before trusting the score.

## 5. Where to change things

| I want to… | Edit |
|---|---|
| change the LLM / model name | `config.py` → `LLM_BACKEND`, `LLM_MODELS` |
| change the transformer (e.g. `microsoft/deberta-v3-base`) | `config.py` → `TRANSFORMER_NAME` |
| send more / fewer reports to review | `config.py` → `CONFIDENCE_THRESHOLD` |
| change the LLM instructions | `stage1b_simplifier/prompts.py` |
| add a JSON field | `stage1b_simplifier/schema.py` (+ gold file + `evaluate.py`) |
| add another classifier | new class following `stage1a_classifier/base.py`, register it in `stage1a_classifier/__init__.py` |
