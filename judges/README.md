# Clinical matching of diagnoses and evaluation of generated insights

[run.py](run.py) prepares, submits, and collects the model judges for free-text diagnoses and generated insights. The [prompts folder](prompts/) contains the exact templates. The runner uses the OpenAI Batch transport from the neighboring [zero-shot project](../zero_shot/README.md).

| Protocol | Stage 1 | Stage 2 and scoring |
| --- | --- | --- |
| `diagnosis` | [Diagnosis shortlist](prompts/diagnosis_shortlist.yaml). GPT-5.4 with reasoning disabled screens anonymous, zero-based List A and List B pairs for broad similarity. Use `--shortlist-model gpt-6.2-sol` for the medium-reasoning pilot setting. | [Discharge-note SDBench adaptation](prompts/diagnosis_pair_discharge_ehr.yaml). GPT-6.2 Sol medium scores each shortlisted pair from 1 to 5 with the full corrected discharge note as context. |
| `conclusions` | [Per-reference developer prompt](prompts/conclusion_recall_developer.txt) and [user template](prompts/conclusion_recall_user.txt). GPT-6.2 Sol (medium) sees one report reference and every predicted statement for that case. | Returns 0 or 1 for each reference independently. An empty list recovers no reference insights. Reports micro-recall and the proportion of scored lists with any match. |
| `conclusions-pairwise` (pilot) | [Insight shortlist system](prompts/conclusion_shortlist_system.txt) and [user](prompts/conclusion_shortlist_user.txt) messages. GPT-6.2 Sol medium pairs zero-shot discharge-note statements in List A with report-derived statements in List B. | [Pairwise insight rubric](prompts/conclusion_pair_v4.yaml). GPT-6.2 Sol medium compares Statement A from the report with Statement B from the note and emits one digit from 1 to 5. |
| `diagnosis-text-only` | [Supplementary text-only rubric](prompts/diagnosis_text_only.txt). GPT-6.2 Sol medium judges both lists and returns indexed one-to-one matches scored 4 or 5. | The validated match list supplies the counts directly. |
| `diagnosis-original` | [Original semantic judge](prompts/diagnosis_original.txt). The saved Sol-medium audit prompt returns binary match flags aligned to the two lists. | The runner checks lengths, binary values, and equal matched counts. It sends the archived request body through Batch. |

The diagnosis and pairwise pilot protocols use two stages. For those protocols, each shortlist preserves indexed pairs, and each distinct case and text-pair combination is judged once at Stage 2. Scores 4 and 5 become eligible edges in maximum one-to-one matching. Unmatched items contribute false positives or false negatives. Valid empty lists are scored without model calls. Unusable model outputs and unresolved judge responses have separate statuses. Output metrics include coverage, micro-precision, micro-recall, micro-F1, and exact-set accuracy.

Binary outcomes, postoperative day, and ICD categories use deterministic comparison. Source-grounded EHR edit verification is already part of the [error pipeline](../error_pipeline/README.md).

## Inputs

- **Model outputs** use a completed [zero-shot run](../zero_shot/README.md) or JSONL or gzipped JSONL with `pmcid`, `model`, `effort`, `task`, `valid_output`, and the validated list in `parsed_prediction` or `statements`. Use the study outputs to reproduce the paper's formatting-recovery and exclusion choices.
- **Diagnosis references** use the completed [task labeling bundle](../task_labeling/README.md) or CSV or JSONL with `pmcid` and `textual_discharge_diagnoses`. The primary diagnosis protocol also needs the full corrected note in `ehr`.
- **Reference insights** come from the [prepared cohort](../README.md#quick-start) or the completed [clinical-course report extraction](../conclusion_labeling/README.md). The reader accepts JSONL with `pmcid` and `statements` or `findings`, and cohort JSON with `case` and `case_conclusions` entries. The 100-report novelty evaluation uses its own extraction prompt.

## Run locally

Run from this directory with Python 3.12. Preparation is offline. For an independent run, set the input paths and protocol once. Use a separate run directory for each protocol or set of model outputs.

```text
python run.py prepare --protocol diagnosis --forecasts ../zero_shot/runs/parent --references ../task_labeling/runs/parent/dataset --run-dir runs/diagnosis
python run.py prepare --protocol conclusions --forecasts ../zero_shot/runs/conclusions --references report_conclusions.jsonl --run-dir runs/conclusions
```

Set `OPENAI_API_KEY` before sending batches. `submit` sends the currently prepared shards. `collect` records terminal responses and prepares newly eligible work locally. `once` performs one collection and submission pass, and `watch` continues until all required judgments resolve or a case needs attention.

```text
python run.py watch --run-dir runs/diagnosis
python run.py evaluate --run-dir runs/diagnosis
```

Each run retains the frozen prompts, SQLite request ledger, batch requests and raw responses. `results/forecasts_judged.jsonl`, `pair_scores.jsonl`, and `metrics.json` contain the evaluated lists, pair scores, and metrics. Check the `complete` field when evaluating a run in progress. A fresh run regenerates automated judgments, including shortlist results originally reused from the model pilot runs. The manuscript's human pilot annotations are separate reference assets.

The [per-model statistics runner](../model_statistics/README.md) combines these judge results with deterministic outcome scoring and exports per-setting tables.

The 17-setting insight list analysis uses `--protocol conclusions`. See [model coverage](../zero_shot/README.md#matching-the-papers-model-coverage) for the settings in that comparison. The [statistics runner](../model_statistics/README.md) computes the common usable cohort across the supplied judge runs. An older frozen pairwise run keeps its original protocol when resumed. Its metrics carry the historical identifier `conclusions`. New binary recall exports use `conclusions-recall`.
