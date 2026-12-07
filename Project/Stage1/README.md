# Bugroup Stage 1: triage

Stage 1 classifies a report, routes uncertain or incomplete cases to review,
and simplifies actionable reports into package 0's shared JSON contract.
Only accepted reports proceed automatically.

## Setup and configuration

Use Python 3.10+ and install `requirements.txt`. Transformer training also
requires PyTorch and downloads `roberta-base` from Hugging Face when it is not
cached. The simplifier backend is set in `config.py` (`ollama`, `claude`, or
`openai`); configured model identifiers are `qwen2.5:7b`, `claude-haiku-5-5`,
and `gpt-4o-mini`, respectively. API backends require their provider's
environment variable. Ollama runs locally at `OLLAMA_URL`.

The classifier sets a random seed for split creation and training. The
transformer model identifier is configured as `TRANSFORMER_NAME`; its upstream
revision is not pinned, so fully repeatable transformer runs should record and
reuse the exact downloaded model revision and software environment.

## Reproducible classifier evaluation

Run commands from this `Stage1` directory:

```powershell
python -m stage1a_classifier.train --model both --data data\pilot.csv `
  --dataset-version pilot-2026-01 `
  --split-manifest results\pilot-2026-01-splits.json
```

The CSV requires `text,label`, with labels `valid_bug`, `spam`, or
`missing_info`. For production evaluation, also provide stable UUID
`report_id` values and a `group_id` shared by all revisions, rewrites,
translations, copies, and reports for the same bug. If IDs are omitted,
report IDs are generated from the dataset version and row position; only
identical normalized text is grouped automatically. The manifest version
includes the dataset's SHA-256 fingerprint, even when a human-readable
`--dataset-version` is supplied. The system cannot reliably
discover paraphrases, so assign their group IDs before splitting.

The runner creates a package 0 split manifest and will reuse it without
changing assignments. It errors if the dataset version, seed, or group
membership differs; use a new version and manifest path for a genuinely new
dataset. Splits are approximate 70/15/15 by whole group. A seeded search picks
the best size/class balance from group-safe candidates; infeasible
stratification and small-group limitations must be reported rather than
breaking groups.

Both classifiers use the same persisted split. The review threshold is tuned
only on validation data: maximize automation coverage while meeting the
configured spam-precision target (`SPAM_PRECISION_TARGET`, default 0.95).
Scores at or below the selected threshold and all missing-info predictions go
to review. If the target cannot be reached,
the runner reports that and avoids automatic spam rejections. Model selection
uses validation Macro-F1 (ties: spam precision, then lower review rate). The
held-out test is evaluated only after these choices; it must not be used to
change the model, threshold, prompt, or configuration.

Reported Macro-F1 is over raw classifier labels for all reports. Spam
precision is among high-confidence automatic spam rejections, and review rate
includes both below-threshold predictions and all `missing_info` predictions.
The split manifest, model-specific validation/test metrics, and selected
model are saved under `results/`; each trained model stores its selected
threshold for use by `stage1_triage.py`. Model directories are not overwritten;
when a default directory already exists, a run-specific directory is created.
Model weights are ignored by Git; use the relative `model_path` in the
evaluation JSON with `--classifier`.

## Stage 1 output contract

Every triage result is validated against
`../Contracts/schemas/triage-result.schema.json`; package 0 input records can
be passed through `Triage.process_input()` and are validated against the
input-report schema. Results contain the required version and UUIDs, a
workflow status, predicted class, explicitly uncalibrated classifier score,
contract reason codes, and either a contract-shaped structured report or
`null`. Unknown simplified fields are listed in `unknown_fields`. Invalid
LLM JSON and missing information route to review, not rejection. Plain-text
CLI inputs are a convenience mode that creates a new report UUID per run.

```powershell
python stage1_triage.py "When I open the map after saving the game crashes"
python stage1_triage.py --file reports.txt --classifier saved_models\baseline `
  --backend ollama
python -m stage1b_simplifier.evaluate --backend ollama
```

## Simplifier evaluation

The gold set is a development fixture. The evaluator reports schema/JSON
validity, per-field exact or overlap accuracy, and missing-information
decision accuracy. It saves every output for human faithfulness review.
Faithfulness cannot be inferred reliably from word overlap; annotate each
report as `supported`, `unsupported`, or `uncertain` in a JSONL file and rerun:

```powershell
python -m stage1b_simplifier.evaluate --backend ollama `
  --faithfulness-annotations results\faithfulness.jsonl
```

Annotation example:

```json
{"report":"The game has problems","faithfulness":"supported"}
```

## Data limitations and known risks

The repository currently contains only AI-authored starter reports and a small
simplifier gold fixture; **there is no real pilot dataset in the repository**.
No quality claim or real-pilot model comparison can be made from these
fixtures. Supply adjudicated pilot labels and rewrite groups, run the command
above, and report test results once after validation-based selection. Small or
imbalanced group counts can make class-stratified partitions impossible and
metrics unstable. Classifier scores are uncalibrated. Faithfulness is a human
adjudication task. The prompt, selected backend, model identifier/revision,
software versions, and manual adjudication procedure should accompany any
reported results.

The recorded starter-fixture smoke run used 104/23/23 train/validation/test
reports. Its held-out test Macro-F1 was 0.606 for TF-IDF/logistic regression
and 0.870 for RoBERTa; both had 1.000 spam precision and a 47.8% review rate.
These are reproducibility checks on AI-authored data, not evidence that the
transformer is better on production reports.
