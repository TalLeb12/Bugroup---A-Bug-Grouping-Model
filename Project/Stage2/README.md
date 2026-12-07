
# Stage 2: duplicate candidates and merge decisions

Stage 2 preserves the TF-IDF and pretrained Sentence-Transformers embedding
rankers as retrieval baselines. Similarity does not prove two reports describe
the same actionable bug; final merges require an explicit LLM decision.

## Install Stage 2 dependencies

From `Project/Stage2`:

```powershell
python -m pip install -r requirements.txt
```

The embedding model weights are downloaded the first time the embedding
checker runs, then cached locally. Report text is encoded on your machine and
is not sent to an inference API. The model uses an available GPU automatically
or falls back to CPU; pass `--device cpu` or `--device cuda` to select one.

## Input format

The new report is one JSON object. The collection is a JSON array of report
objects. Each can either be a structured report directly or a Stage 1 triage
result with the structured report under `"structured"`. The fields used are
`what_happened`, `steps`, and `location`.

Example report:

```json
{
  "what_happened": "The game crashes when opening the map",
  "steps": ["Save the game", "Open the map"],
  "location": "Map screen"
}
```

## Run it

From `Project/Stage2`:

```powershell
python embedding_checker.py --new new_report.json --collection reports.json
```

There is also a balanced, synthetic example set:

```powershell
python embedding_checker.py --new examples\new_report.json --collection examples\reports.json
```

In that set, collection indexes `0` and `1` are intended near-duplicates;
indexes `2` and `3` are intended non-duplicates. These examples are for
testing the command, not measuring real-world accuracy.

Run the embedding checker with the same files:

```powershell
python embedding_checker.py --new examples\new_report.json --collection examples\reports.json
```

The default model is `sentence-transformers/all-MiniLM-L6-v2`, and its
starting cosine-similarity threshold is `0.7`. Override these with `--model`
and `--threshold`. The threshold is provisional and must be evaluated using
reviewed pairs.

Evaluate the embedding model on the reviewed pairs and compare several
thresholds:

```powershell
python evaluate_embeddings.py --pairs examples\labeled_pairs.jsonl
```

The output includes each curated pair's similarity and precision/recall counts
for each threshold.

For labeled pair examples, see `examples/labeled_pairs.jsonl`. Each line is a
JSON object containing two structured reports, a `label`, a `review_status`,
and a `pair_type`. The working definition is strict: a duplicate must have
both a similar symptom and similar reproduction context (the steps and
conditions that trigger it). Sharing only a symptom or only a context is a
hard negative and is labeled `not_duplicate`.

The evaluator excludes rows marked `pending`. The 24 current pairs are
synthetic, curated development examples: 12 paraphrased duplicates and 12
hard negatives. Positive pairs paraphrase both the symptom and reproduction
context rather than relying on identical wording. Negative pairs deliberately
share either the symptom or context, but not both. All current rows are marked
`reviewed` against this definition. These examples are useful for development
and regression checks, but they are not real-world validation and cannot
establish reliable performance on incoming reports.

The checker ranks by cosine similarity of the complete structured report text.
The threshold is a starting point, not a proven value. It should be checked
using examples labeled as duplicates and non-duplicates. Use `--threshold` to
change the cutoff.

Use `examples/labeled_pairs.jsonl` to evaluate embedding threshold changes
against the agreed definition. Treat its scores as development-set results,
not an unbiased estimate of production accuracy. Once real reports become
available, add a separate representative, human-labeled set before making
reliability claims.

## Safe match and merge flow

The original TF-IDF implementation is available as `tfidf_checker.py`. Both
rankers expose `rank_reports()` and `retrieve_candidates(report, k, threshold)`
with collection indexes and similarity scores. Existing `embedding_checker.py`
and its `find_candidates()` command remain available.

`match_report.py` retrieves at most `k` canonical bugs, then asks a local
Ollama model to return exactly one of `merge`, `do_not_merge`, or `abstain`
with a short rationale. Vague reports (fewer than two informative symptom
words or no reproduction steps/location) abstain before an LLM call. The
runtime checks candidates in rank order and stops at the first accepted match,
so an incoming report can update no more than one canonical bug. Only `merge`
appends the report ID to `source_reports` and updates `report_count`; all other
outcomes leave bug records unchanged. Invalid LLM output is an error, never a
merge fallback.

From `Project/Stage2` (Ollama must be running and the selected model available):

```powershell
python evaluate_matching.py --pairs real_pilot_groups.jsonl `
  --llm-model qwen2.5 --output calibration.json
python match_report.py --new incoming.json --collection canonical_bugs.json `
  --output updated_bugs.json --audit decision.json --calibration calibration.json
```

The match command requires the calibration output so it uses the retrieval
threshold, `k`, ranker, and models selected on validation data rather than
unvalidated command defaults.

The JSON audit includes the decision, rationale, threshold, `k`, scored
candidates, candidate-level decisions, selected bug ID, and timestamp. The
canonical-bug schema 1.1.0 permits `report_count`; when present, it must equal
the number of source reports. A successful merge upgrades a 1.0.0 canonical
bug record to 1.1.0 before adding the count.

## Validation and pilot evaluation

`evaluate_matching.py` selects threshold and `k` using only `validation`
groups, then reports held-out `test` metrics for cosine-only and
embedding-plus-LLM decisions. Selection is precision-first (recall and F1
break ties). Metrics include pairwise precision, recall, F1, coverage,
abstentions, and candidate recall@k; abstentions are not counted as true
negatives. Use `--ranker tfidf` to evaluate the preserved TF-IDF baseline
instead of embeddings.

The evaluator requires JSONL candidate groups. Each line contains
`query_id`, `query_report_id`, `split` (`train`, `validation`, or `test`),
`dataset_type` (for example `real-pilot`), `report_a`, and `candidates`.
Each candidate has a unique `candidate_id`, `report`, `label`
(`duplicate`, `not_duplicate`, or `unknown`), and `review_status`
(`reviewed` or `adjudicated`). Keep every report/candidate ID in one split;
the evaluator rejects cross-split leakage. `unknown` labels are excluded from
pair metrics and abstentions are reported separately.

```powershell
python evaluate_matching.py --pairs real_pilot_groups.jsonl `
  --llm-model qwen2.5 --thresholds 0.5 0.6 0.7 0.8 0.9 --k-values 1 3 5 10 `
  --output evaluation.json
```

No real-pilot labeled group dataset is included in this repository. Therefore
this code enables reproducible pilot metrics but does not claim or fabricate
real-pilot results. The existing 24 synthetic pairs remain development
fixtures and are not suitable for validation/test threshold selection.
