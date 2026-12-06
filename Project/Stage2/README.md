
# Stage 2: duplicate candidates

Stage 2 provides two approaches for comparing structured reports:

- `duplicate_checker.py`: a TF-IDF wording baseline.
- `embedding_checker.py`: a pretrained Sentence-Transformers model that
  compares report meaning using local embeddings.

Neither approach proves two reports share a root cause. Treat matches as
candidates for review.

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
python duplicate_checker.py --new new_report.json --collection reports.json
```

There is also a balanced, synthetic example set:

```powershell
python duplicate_checker.py --new examples\new_report.json --collection examples\reports.json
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

The TF-IDF output lists collection indexes whose whole-report cosine
similarity meets the threshold. A candidate must also have at least two
non-common words in its `what_happened` field, and at least 60% of the distinct
words in that field must overlap. The embedding checker instead ranks by
cosine similarity of the complete structured report text.

Both thresholds are starting points, not proven values. They should be
checked using examples labeled as duplicates and non-duplicates. Use
`--threshold` to change the cutoff.

Use `examples/labeled_pairs.jsonl` to evaluate embedding threshold changes
against the agreed definition. Treat its scores as development-set results,
not an unbiased estimate of production accuracy. Once real reports become
available, add a separate representative, human-labeled set before making
reliability claims.
