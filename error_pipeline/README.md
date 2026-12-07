# EHR error detection, correction, and verification

This project audits the constructed EHRs against their source case reports. It accepts the audited output of [EHR creation](../ehr_creation/README.md) or a JSONL file of constructed records with `pmcid`, `case_report`, and `generated_ehr` fields.

## Pipeline

1. [Freeze input identities and texts](pipeline/inputs.py). Save each source report and original EHR with their hashes and the exact run prompts.
2. [Detect errors and compute section consensus](pipeline/detection.py). Submit five separate detector requests per EHR. Normalize section aliases and count at most one vote per section from each audit. A section is flagged at three votes. Zero flagged sections retain the original EHR. One or two route to correction. More than two are retained in the exclusion file.
3. [Validate the proposed correction](pipeline/correction.py). Require decisions for every finding, exact source quotes, and unique edit anchors. Reject overlapping groups and edits that alter section headers. Correction can also abstain or identify a source inconsistency.
4. [Verify proposed groups](pipeline/verification.py). Send the source, original note, candidate note, and valid proposals to a separate model call. Apply only accepted groups that pass the evidence and patch checks. The [patch engine](pipeline/patches.py) reapplies those groups to the original EHR.
5. [Export the cohort and audit](pipeline/dataset.py). Reconcile all inputs, preserve the original and corrected notes, and export the exclusions, unresolved tasks, group audit flags, and completion manifest. The corrected note is `generated_ehr_after_correction` in `dataset/curated_ehrs.jsonl`.

## Recorded presets

| Preset | Prompts | Detector format handling |
| --- | --- | --- |
| `parent` | [June workflow using the original schema](prompts/parent/) | All five valid responses required by default |
| `extension` | [November extension using the revised schema](prompts/extension/) | Documented format recovery enabled by default |

Both presets request GPT-5.4 with reasoning effort `none` and a 10,000-token cap. Detection uses temperature 0.7 and XML responses. Correction and verification use strict JSON schemas. The recorded request IDs, message roles, and request settings are defined in [requests.py](pipeline/requests.py) and [configs](configs/).

The [coordinator](pipeline/coordinator.py) preserves submissions and raw responses, retries eligible failures with their original inputs, and records unresolved tasks. The [documented format recovery](pipeline/format_recovery.py) can normalize a sole `OMISSION` flag only after ordinary retries and exact evidence checks. After up to five attempts for a malformed detector slot, it can accept three agreeing valid audits when one or two slots still contain unparseable outputs. It logs those denominator exceptions and leaves the raw responses intact. Select either policy explicitly with `--format-recovery strict` or `--format-recovery documented`.

To reproduce a publication subset such as the June cohort, pass its selected constructed records as the input.

## Run locally

The code uses the Python 3.12 standard library. Run these commands from this directory.

```text
python run.py prepare --source ../ehr_creation/runs/parent/dataset --preset parent --run-dir runs/parent
```

`prepare` writes the five detector request sets locally. Set `OPENAI_API_KEY` in your environment before running a Batch submission. Use `once` for one submission and collection pass, or `watch` to continue until completion or an unresolved case needs attention.

```text
python run.py once --run-dir runs/parent
python run.py watch --run-dir runs/parent
```

Raw requests, receipts, and model responses remain under `batches/`. The latest state is in `status.json`, and `results/unresolved_tasks.jsonl` lists cases waiting for required work. Use `dataset/dataset_manifest.json` to distinguish complete output from in-progress exports.
