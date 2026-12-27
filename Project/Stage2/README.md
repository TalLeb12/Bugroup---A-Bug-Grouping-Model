# Bugroup – Stage 2: Merging identical bugs

Takes the **accepted** reports from Stage 1 and merges reports that say exactly the same thing in different words into one bug with a report count. A more general or ambiguous report is **not** merged: it stays a separate bug and is flagged for review.

```
accepted report ──► 2A embedder ──► vector ──► k nearest bugs (cosine)
  (from Stage 1)                                      │
                                                      ▼  most similar first
                                    2B LLM: same bug? ──same──────► merged (count + 1)
                                                      ──different──► next candidate
                                                      ──unsure─────► next candidate, remembered
                                                      │
                                                      ▼  no candidate left
                                                   new bug  (+ needs_review if the LLM was unsure)
```

## Project layout

Put this folder **next to** the Stage 1 folder:

```
Project/
├── Stage1/                     ← your Stage 1 (writes results/triage_results.json)
└── Stage2/
    ├── config.py                  ← every setting (paths, models, thresholds) in one place
    ├── stage2_merge.py            ← connects 2A and 2B: run this on Stage 1's output
    ├── evaluate_merging.py        ← the comparison: cosine only → Embedding + LLM → + Abstain
    ├── stage2a_embedder/          ← 2A: structured report → vector, nearest bugs
    │   ├── data.py                   load the JSONL, split 70/15/15 by bug
    │   ├── text.py                   which JSON fields go into the vector
    │   ├── base.py                   the interface every embedder follows
    │   ├── baseline.py               TF-IDF vectors (baseline)
    │   ├── transformer.py            BGE-M3, fine-tuned on duplicate groups (proposed method)
    │   ├── index.py                  the vector index: add, search k nearest bugs
    │   ├── metrics.py                Recall@k, pairwise Precision / Recall / F1
    │   └── train.py                  train + evaluate + save
    ├── stage2b_matcher/           ← 2B: LLM decides same / different / unsure
    │   ├── schema.py                 the answer format (checked with pydantic)
    │   ├── prompts.py                the LLM instructions – edit wording here
    │   ├── llm_clients.py            Ollama / Claude / OpenAI (same as Stage 1B)
    │   ├── matcher.py                call LLM, parse JSON, retry if broken
    │   └── evaluate.py               Precision / Recall / F1 + abstain rate on labeled pairs
    └── data/
        ├── bug_reports.jsonl         113 reports in 56 bugs (same bug_id = duplicates)
        └── matcher_gold.jsonl        29 hand-labeled report pairs: same / different / ambiguous
```

## 1. What to install

**Python 3.10+**, then in the `Stage2` folder (or reuse Stage 1's `.venv` and just run the last line):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate

# PyTorch with GPU support – pick your CUDA version at https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

**The LLM** is set up exactly as in Stage 1 (`ollama pull qwen2.5:7b`, or set `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`). See the Stage 1 README.

**GPU memory:** fine-tuning BGE-M3 needs about 12 GB. On a smaller GPU, either set `EMBEDDING_NAME = "BAAI/bge-small-en-v1.5"` in `config.py`, or use BGE-M3 without fine-tuning (`--epochs 0`, which only needs about 3 GB).

## 2. Run it

All commands are run **from the `Stage2` folder**.

```bash
# 2A – train and evaluate the embedder (prints Recall@k, the cosine baseline, saves to saved_models/)
python -m stage2a_embedder.train --model baseline
python -m stage2a_embedder.train --model transformer               # downloads BGE-M3 the first time
python -m stage2a_embedder.train --model transformer --epochs 0    # BGE-M3 as is, no fine-tuning

# 2B – evaluate the LLM matcher on the labeled pairs
python -m stage2b_matcher.evaluate --backend ollama
python -m stage2b_matcher.evaluate --backend claude --no-abstain

# The comparison from the proposal, on the test bugs
python evaluate_merging.py --embedder saved_models/transformer --backend claude

# Full Stage 2 on Stage 1's output – no path needed, it finds Stage 1 on its own
python stage2_merge.py
python stage2_merge.py --embedder saved_models/transformer --backend claude
python stage2_merge.py --method cosine          # baseline, no LLM
```

**How it finds Stage 1's output:** it looks for `../Stage1/results/triage_results.json`. If that is missing (for example, you used `--out` with another name, or the folder has another name), it searches every `results/*.json` in the folders next to `Stage2`, keeps only files written by `stage1_triage.py`, and takes the newest. It prints which file it used. Use `--input <file>` to choose one yourself.

**The bug store keeps growing:** bugs are saved to `results/bugs.json`. Run Stage 1 on new reports, then `python stage2_merge.py` again: the new reports are checked against the bugs already there. A file that was already merged is skipped, so nothing is counted twice. `--fresh` starts over.

**Output:**
- `results/bugs.json` (input for Stage 3): every bug with `bug_id`, `title`, `location`, `report_count`, `needs_review`, `possible_duplicate_of`, and its reports, each with why it was merged
- `results/merge_run.json`: this run's decisions, including every candidate the LLM checked and its reason

## 3. What the numbers mean

**2A** – *Recall@k* = for each report, is its real bug among the k nearest bugs? If not, the LLM never sees it, so this is the ceiling for everything after it. Choose `CANDIDATE_K` in `config.py` as the smallest k with high validation recall (proposal: compare 5, 10, 20). Training also prints the **cosine-only baseline**: the similarity threshold with the best F1 on validation, scored on test. It also picks the **candidate minimum similarity**: candidates less similar than this are not sent to the LLM. It keeps 95% of real duplicates (`CANDIDATE_KEEP_SHARE`) and prints how many LLM calls that saves.

**2B** – *Precision* = of the pairs the LLM called "same", how many really are. This is the one to protect, because a wrong merge hides a real bug ("missing a merge is better than merging two different bugs"). *Recall* = of the real duplicates, how many it found. "unsure" counts as not merged. The output also breaks the answers down by pair type. *Wrong merges on ambiguous pairs* (a general report merged with a specific one) should be 0.

**End to end** (`evaluate_merging.py`) – *pairwise* Precision / Recall / F1 over every pair of test reports: a pair is positive if both ended up in the same bug. The table also shows how many bugs were found, how many were sent to review and how many LLM calls were made, so you can compare cost too.

## 4. About the starter data — important

Like in Stage 1, `bug_reports.jsonl` and `matcher_gold.jsonl` were **written by an AI** to get you started. They are for development only: scores on them show that the code works, not how good the model really is. The test split has only about 9 bugs, so expect noisy and optimistic scores. Final numbers come from the real pilot set.

What is in it on purpose:
- **Duplicates** in different player voices ("crash to desktop every time i check the map after a quicksave")
- **Hard negatives**: different bugs in the same place ("no sound in level 3" vs. "lag when attacking in level 3"), and the same symptom in different places ("crash when opening the map" vs. "crash when opening the inventory")
- **General reports** as their own bug ("Level 3 feels a bit laggy"), which must not be merged

The `structured` field is exactly what Stage 1B outputs, so the training data looks like what Stage 2 sees in real use. The reports in `matcher_gold.jsonl` are about different bugs than the ones in `bug_reports.jsonl`. The worked examples in `prompts.py` appear in neither file.

**To use your own pilot set:** one JSON line per report, `{"bug_id": "...", "report": "...", "structured": {...}}`. You can get `structured` by running your reports through Stage 1 and copying it from `triage_results.json`. Then:
`python -m stage2a_embedder.train --model transformer --data data/pilot_set.jsonl`
`python evaluate_merging.py --embedder saved_models/transformer --data data/pilot_set.jsonl`
For 2B, add lines to `matcher_gold.jsonl` in the same format.

**Public Bugzilla duplicates** (proposal: Lazar et al. / Zhang et al.) can be converted to the same format: one `bug_id` per duplicate group, with `structured` produced by running each report through Stage 1B.

## 5. Where to change things

| I want to… | Edit |
|---|---|
| change the embedding model | `config.py` → `EMBEDDING_NAME` |
| skip / change fine-tuning | `config.py` → `EMBEDDING_EPOCHS` (or `--epochs`) |
| look at more / fewer candidates | `config.py` → `CANDIDATE_K` |
| send more / fewer candidates to the LLM | `config.py` → `CANDIDATE_KEEP_SHARE`, or set `CANDIDATE_MIN_SIMILARITY` |
| change which fields go into the vector | `config.py` → `EMBED_FIELDS` |
| change the merging method | `config.py` → `MERGE_METHOD` (or `--method`) |
| change the LLM / model name | `config.py` → `LLM_BACKEND`, `LLM_MODELS` |
| change the LLM instructions | `stage2b_matcher/prompts.py` |
| change where Stage 1's output is looked for | `config.py` → `STAGE1_DIR`, `STAGE1_RESULTS` |
| add another embedder | new class following `stage2a_embedder/base.py`, register it in `stage2a_embedder/__init__.py` |
| handle millions of reports | swap `stage2a_embedder/index.py` for FAISS (same `add` / `search`) |
