# Bugroup data and evaluation contracts

These contracts are the version 1 boundary between work packages. JSON files
are UTF-8; IDs are opaque UUIDs and schema versions use `MAJOR.MINOR.PATCH`.
The schemas are in `schemas/`, with linked examples in `fixtures/`.

## Pipeline contracts

| Work package | Input | Output | Boundary |
|---|---|---|---|
| Report ingestion | Source record and source-system key | `input-report` | Preserve original text and source identity; revisions do not create a new report ID. |
| Triage | `input-report` | `triage-result` | Classify as accepted, rejected, or review; only accepted reports proceed automatically. |
| Duplicate resolution / canonicalization | Accepted triage results and candidate pairs | `canonical-bug` records and pair labels | A model proposes candidates; a duplicate decision does not itself establish a root cause. |
| Root-cause analysis | Canonical bugs, source reports, and evidence | `root-cause-hypothesis` and `root-cause-link` | Keep hypotheses separate from confirmed links; unknown evidence stays unknown. |
| Retrieval / ranking | Query report and canonical-bug index | `ranked-output` | Return ordered candidates or an explicit review/abstain/no-candidates outcome. A ranking is not a merge decision. |
| Evaluation | Pair labels and split manifest | Metrics by task and split | Use adjudicated labels; tune on validation only and report final metrics on the held-out test set. |

Validate records against the exact declared schema version. Minor versions may
add optional fields; consumers must explicitly support that version rather
than silently dropping fields they do not understand. Incompatible shape or
meaning changes require a major version.

## IDs and source provenance

- `report_id` identifies a source report, not its text. Derive it as UUIDv5
  from a persistent namespace for the source installation plus the
  source-system name and immutable native report ID. If the source has no
  stable ID, mint a UUID once at ingestion and persist the mapping. Do not
  derive IDs from report text, which changes during edits and rewrites.
- `revision` increases when the source report is edited; the `report_id`
  remains unchanged. Preserve prior revisions in the ingestion store.
- `triage_id`, `bug_id`, `hypothesis_id`, `link_id`, and `ranking_id` are
  minted once and persisted. Re-running a model creates a new result record;
  it does not overwrite the identity of the source report or canonical bug.
- A canonical bug retains every contributing `source_report_id` in
  `source_reports`. On merge, keep the retired bug record and point
  `superseded_by` at the surviving ID; never reuse or silently delete IDs.
  Splits create new bug IDs and update source-report links with an audit trail.
- `report_count`, when present on a canonical bug, is derived from and must
  equal the number of entries in `source_reports`; merge code updates it only
  after an accepted duplicate decision. This optional field is introduced in
  canonical-bug schema 1.1.0; a merge that adds it upgrades a 1.0.0 record to
  1.1.0.
- IDs are not evidence of equivalence. Cross-source duplicate detection uses
  the pair labels and adjudication rules below.

## Decision vocabulary and confidence

- **Unknown** is an evidence value, not a negative label. Use null or the
  explicit `unknown` enum when the report does not say. Do not infer a fact
  from an absent field. In pair annotation, `unknown` means evidence is
  insufficient to decide either side.
- **Review** is a workflow outcome: a human decision is required. Triage uses
  `status: review` for uncertain classification, missing actionable detail,
  or invalid structured output. Ranking uses `status: review` when candidates
  need inspection. Review is not a class label and must not be scored as
  accepted/rejected or duplicate/not-duplicate.
- **Abstain** means the system intentionally makes no automated decision.
  Ranking uses `status: abstain` when it cannot safely return a ranked result
  (for example, no usable query evidence). Keep this distinct from
  `no_candidates`, which means a search ran and found none above its operating
  threshold. Abstentions are reported separately in evaluation; do not count
  them as true negatives.
- **Confidence** describes certainty in a particular predicted decision,
  never report quality or similarity by itself. A calibrated probability
  estimates the chance the stated decision is correct on data from the same
  population. An uncalibrated score is only a model score and must not be
  presented as a probability. Similarity scores are ranking features, not
  confidence. `null` with kind `unknown` means no defensible confidence is
  available.

At triage, confidence refers to the predicted class; low confidence routes to
review and does not change the report's ground-truth label. At pair adjudication, labels are human judgments, not model confidence scores;
the rationale and review status document the decision. Disputed or insufficient
evidence is `unknown`. For root
cause hypotheses and links, confidence concerns the stated causal hypothesis
or bug-to-cause link, not whether two reports look alike. For ranking,
similarity score orders candidates; only a separately calibrated
`match_confidence` can be interpreted probabilistically.

## Pair-labeling guidelines

Annotate two distinct tasks independently. A duplicate is the *same
actionable bug instance/type*, not merely a similar symptom. A root-cause pair
asks whether two canonical bugs share an underlying cause; duplicate labels
must not be copied into root-cause labels.

| Task | Positive | Negative | Insufficient evidence |
|---|---|---|---|
| Duplicate | `duplicate`: materially same symptom and reproduction conditions, with compatible location/context; wording may differ. | `not_duplicate`: a material symptom, trigger, affected object, or outcome differs. | `unknown`: vague, contradictory, or missing details prevent a stable judgment. |
| Root cause | `same_root_cause`: evidence supports the same underlying defect/mechanism, even if symptoms differ. | `different_root_cause`: evidence supports distinct causes; similar symptoms alone are insufficient. | `unknown`: no diagnostic evidence or competing plausible causes remain. |

Use the following examples to calibrate annotators:

- “Opening the map after saving crashes” vs. “After saving, the map closes
  the game”: duplicate, if both refer to the same map context and conditions.
- “The map crashes after saving” vs. “The map shows blank tiles on first
  launch”: not duplicate (different outcome and trigger), even though the
  location is shared.
- “The game crashes” vs. “The game crashes”: unknown without useful context;
  identical generic wording is not proof of duplication.
- Two different menus both freeze: unknown for root cause unless evidence
  ties them to the same mechanism. A shared symptom is not a shared cause.
- Two different symptoms caused by the same documented corrupted-save
  subsystem: same root cause, but not necessarily duplicates.
- Reports that are similar but differ on platform/build or exact trigger:
  use unknown when those details could change the decision; do not force a
  positive or negative label.

Record annotator rationale and adjudication in pair-label records. Keep
unresolved disagreement as `unknown`; do not turn majority guesses into
ground truth. Pair labels should cite the source report or canonical bug IDs
used to make the decision.

## Train / validation / test rules

1. Assign splits before augmentation, paraphrasing, deduplication training, or
   model tuning. Keep an immutable split manifest with dataset version,
   seed/method, entity IDs, and assignment.
2. Build leakage groups as connected components: connect all revisions,
   rewrites, translations, copied/quoted reports, and reports for the same
   canonical bug. For root-cause evaluation, also connect canonical bugs
   known to share a root-cause ID. A whole component belongs to exactly one
   split.
3. Keep all pair examples in the split of their connected component. A pair
   must never bridge splits; do not place a report or derived pair in a
   different split through a new ID, paraphrase, or alternate serialization.
4. Split components, not rows. Stratify components where feasible; document
   class imbalance and any deviations rather than breaking groups to achieve
   exact percentages. Choose proportions appropriate to dataset size (a
   70/15/15 starting point is acceptable only when there are enough independent
   groups).
5. Use training for fitting, validation for model/threshold/calibration
   choices, and test once for final reporting. Do not inspect test outcomes to
   tune. For a time-based production evaluation, freeze the cutoff and keep
   later reports and their related groups out of training/validation.
6. Synthetic examples and current starter data are development fixtures, not
   a representative test set. Report duplicate and root-cause metrics
   separately. State coverage and abstention rate; report performance on
   decided cases separately from overall coverage, and never score abstention
   as a correct negative.

See `schemas/pair-label.schema.json` and
`schemas/split-manifest.schema.json` for evaluation record shapes.
