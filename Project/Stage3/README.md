# Bugroup: Stage 3, Root Cause classifier

Takes the bugs from Stage 2 and puts each one under the **root causes it comes from**, chosen from the game's **list of known root causes** (the catalog). Training gives Stage 3 that list. If no root cause in the list fits a bug, the bug is **Unknown**. Every link has a confidence level and evidence from the reports. The output is the root causes, most bugs first, each with its bugs and counts, then the Unknown bugs.

```
catalog of root causes (from training)
              │
bug ──► LLM: which root causes in the list does this bug come from? (evidence, confidence)
              │
              ├── none, or only below MIN_CONFIDENCE ──► Unknown
              └── 1 or 2 root causes ─────────────────► the bug is put under them
```

- **The LLM never invents a root cause.** It may only answer with ids from the list; any other id is dropped.
- **A bug can have two root causes** when the reports show two faults together (`MAX_CAUSES_PER_BUG`).
- **Unknown is a valid answer.** A one-off mistake (one wrong text, one misplaced object) or a report that says too little gets no root cause. Unknown is better than a wrong root cause.
- **Long lists:** if the game has more than `SHORTLIST_SIZE` root causes (15), only the closest ones (cosine on embeddings) are shown to the LLM for each bug.
- **Model comparison:** the same code runs with a local model or an API model (`--backend`).

## What changed from the hypothesis version

| | Before (hypotheses) | Now (classifier) |
|---|---|---|
| Root causes | The LLM wrote new ones for each bug, then linked and merged them | A fixed list from training (or your own list) |
| Per bug | Up to 2 open hypotheses, each linked to a cause or opening a new one | Up to 2 root causes picked from the list |
| Unknown | Every hypothesis below the confidence threshold | No root cause in the list fits |
| LLM calls per bug | 1 + one per link check + clean-up | 1 |
| Train / validation / test split | By root cause (test causes never seen) | By bug (every cause is known; its test bugs are not) |
| Main metric | Pairwise F1 | Per-bug precision / recall / F1, exact match, macro-F1 |

## Project layout

```
Project/
├── Stage2/                     ← writes results/bugs.json (the input)
├── Stage3_SyntheticData/       ← writes data/synthetic/ (the root causes and bugs to learn from)
└── Stage3/
    ├── config.py                  ← every setting in one place
    ├── stage3_root_cause.py       ← run this on Stage 2's bugs
    ├── evaluate_stage3.py         ← evaluation report for one game
    └── root_cause/
        ├── data.py                   find + load Stage 2's bugs and the synthetic data; split one game by bug
        ├── examples.py               the game's catalog of root causes, and worked examples for the LLM
        ├── schema.py                 the LLM's answer format (checked with pydantic)
        ├── prompts.py                the LLM instructions: edit wording here
        ├── classifier.py             the method above
        ├── store.py                  the root causes and their bugs; saving and loading
        ├── baseline.py               nearest root cause, and plain clustering (the baselines)
        ├── metrics.py                classification and pairwise scores
        ├── llm_clients.py            Ollama / Claude / OpenAI
        ├── llm_json.py               ask for JSON, retry if broken, cache every answer
        ├── embedder.py               BGE-M3 or TF-IDF vectors
        └── train.py                  build the catalog, pick examples and settings, test, save
```

## 1. What to install

Reuse your Stage 2 environment, or `pip install -r requirements.txt`. The LLM is set up as in Stage 1 (Ollama running, or an API key).

**Use a different LLM from the one that generated the synthetic data** (the proposal's rule). By default the synthetic data is written by Claude Sonnet and Stage 3 uses Qwen through Ollama. If you switch Stage 3 to Claude, use Haiku (the default here), not Sonnet.

## 2. Run it

All commands are run **from the `Stage3` folder**.

```bash
# 1. Learn the game's root causes from its synthetic data, test, save
python -m root_cause.train --game ember_hollow
python -m root_cause.train --game ember_hollow --backend claude
python -m root_cause.train --game ember_hollow --embedder tfidf     # no download, no GPU

# 2. The evaluation report (from the cache that training filled, so almost free)
python evaluate_stage3.py --game ember_hollow

# 3. Run on Stage 2's bugs about that game (finds Stage2/results/bugs.json on its own)
python stage3_root_cause.py --game ember_hollow
python stage3_root_cause.py --game ember_hollow --catalog my_root_causes.json   # your own list
python stage3_root_cause.py --game ember_hollow --fresh                         # start over
```

**What training gives Stage 3.** The LLM itself is not changed (no fine-tuning). The chosen game's synthetic data is split **by bug** (70 / 15 / 15). Each root cause's bugs are spread over the three parts, so every root cause is in the list while its test bugs stay unseen.

| Part | Used for |
|---|---|
| the game's root causes | **the catalog**: each root cause's name, system, what is wrong, where it shows up, what players see, and 2 known bugs from the train part |
| **train** bugs | worked examples in the LLM's instructions: one cause, two causes, and Unknown (`FEW_SHOT_EXAMPLES`) |
| **validation** bugs | choosing `MIN_CONFIDENCE`, and the thresholds of the two baselines |
| **test** bugs | the final numbers only |

A root cause with fewer than `MIN_BUGS_TO_SPLIT_A_CAUSE` (3) single-cause bugs keeps them all in train, so the LLM sees at least one. Two-cause bugs and standalone bugs are spread over the parts by the same fractions.

Everything is saved to `saved_models/<game>-<backend>/classifier.json`: the catalog, the examples and the chosen setting. Classifiers trained with the old hypothesis version (`linker.json`) are not read: train again.

**Your own list of root causes (for a real game).** Write the root causes your team knows as JSON and pass it with `--catalog`. `rc_id`, `name`, `system` and `description` are required; `affected_areas` and `typical_symptoms` help the LLM.

```json
[
  {"rc_id": "RC-01", "name": "Audio streaming in large levels", "system": "audio",
   "description": "Sound streams are dropped when a big area loads",
   "affected_areas": ["Ember Mines"], "typical_symptoms": ["sound cuts out", "music stutters"]}
]
```

Worked examples whose answers use root causes not in your list are left out (the Unknown examples always stay).

**The store keeps growing**, like Stage 2. Run Stage 1, then Stage 2, then Stage 3 again on new reports. Only new bugs are classified, and the report counts of known bugs are refreshed. If Stage 2 was rebuilt from scratch, Stage 3 notices and asks for `--fresh`. `--fresh` is also needed after changing the catalog.

## 3. What comes out

In the terminal, and saved as `results/root_causes.md` (readable) and `results/root_causes.json` (input for Stage 4, same format as before):

```
1. RC-04  Audio streaming in large levels  [audio]
   3 bugs, 7 reports, confidence: high
     BUG-0002  No sound in the boss fight (Ember Mines): 4 reports, high
     BUG-0011  Music cuts out in the forest (Forest): 2 reports, medium
...
Root causes with one bug so far: 4
Root causes with no bugs yet: RC-02, RC-09
Unknown (no root cause in the list fits): 2 bugs
```
*(illustrative values, not results)*

## 4. What the numbers mean

`train.py` and `evaluate_stage3.py` print these for the game's test bugs:

- **Precision / Recall / F1:** over the root causes given to each bug. *Precision* = of the root causes we gave, how many were right. *Recall* = of the true root causes, how many we found.
- **Exact match:** the bug got exactly its true root causes. A standalone bug that is Unknown counts as right.
- **Macro-F1:** F1 for each root cause, averaged, so small root causes count as much as big ones.
- **Unknown rate:** split into *standalone bugs* (Unknown is right, so it should be high) and *bugs with a real cause* (Unknown is a miss, so it should be low).
- **Pair F1:** a pair of bugs is positive if they share a root cause (the proposal's metric, slide 14). It is the only score that applies to the clustering baseline, and it needs 2 or more test bugs of the same root cause. It shows "-" otherwise.

Two baselines, both without an LLM:
- **Nearest root cause:** each bug goes to the root cause in the list whose description is closest, or to Unknown below a threshold. The fair comparison for a classifier.
- **Plain clustering** on the bugs' embeddings (the proposal's baseline): groups only, so only Pair F1.

**Make more bugs per root cause for the game you train on.** With the default 5 bugs per root cause, test gets about one bug per cause: the classification scores work, but Pair F1 has no pairs. Set `BUGS_PER_ROOT_CAUSE = 10` in `Stage3_SyntheticData/config.py` and build that game again with `--redo`. Test then gets 2 bugs per cause.

## 5. Where to change things

| I want to… | Edit |
|---|---|
| change the LLM / model name | `config.py` → `LLM_BACKEND`, `LLM_MODELS` (or `--backend`, `--model`), then train again |
| allow 1 or 3 root causes per bug | `config.py` → `MAX_CAUSES_PER_BUG` |
| more or fewer Unknown | train again, or set `min_confidence` in `saved_models/<game>-<backend>/classifier.json` |
| the train / validation / test shares | `config.py` → `VAL_FRACTION`, `TEST_FRACTION`, `MIN_BUGS_TO_SPLIT_A_CAUSE` |
| more / fewer worked examples | `config.py` → `FEW_SHOT_EXAMPLES` |
| how many root causes the LLM sees per bug | `config.py` → `SHORTLIST_SIZE` |
| change the LLM instructions | `root_cause/prompts.py`, then train again |
| use TF-IDF instead of BGE-M3 | `config.py` → `EMBEDDER = "tfidf"` (or `--embedder tfidf`) |
| the settings tried on validation | `config.py` → `MIN_CONFIDENCE_GRID`, `NEAREST_SIMILARITY_GRID`, `CLUSTER_DISTANCE_GRID` |
