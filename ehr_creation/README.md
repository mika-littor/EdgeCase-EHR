# EHR creation from filtered case reports

This project runs the selected two-stage EHR construction pipeline from the ACL paper. It accepts the audited dataset from [download and filtration](../download_and_filtration/README.md), or a JSONL file of retained reports with `pmcid`, `title`, and `content` fields.

## Pipeline

1. [Freeze the inputs](pipeline/inputs.py). Verify source hashes when using an audited filtration dataset, reconcile provenance by PMCID, and save the exact prompts and settings for the run.
2. [Select the encounter and extract evidence](pipeline/stage_01.py). Send the report with the [original Stage 1 prompt](prompts/stage_01.txt). The draft covers the selected encounter through discharge, transfer out of the episode, or inpatient death.
3. [Filter and route the drafts](pipeline/filters.py). Only complete, successful drafts advance. Explicit model rejections are recorded with their reasons. Missing, truncated, refused, and failed API responses are technical outcomes. The [coordinator](pipeline/coordinator.py) retries eligible technical failures using the original input and preserves unresolved outcomes for review.
4. [Rewrite the draft as an EHR](pipeline/stage_02.py). Send the exact Stage 1 draft as the user message. The parent preset uses the [12-section prompt](prompts/stage_02_parent.txt). The extension uses the [11-section prompt](prompts/stage_02_extension.txt), which places relevant inpatient procedures under Brief Hospital Course.
5. [Audit and package the results](pipeline/dataset.py). Join source, draft, and EHR by PMCID. Report missing or empty diagnoses and header issues in separate audit files. Both findings can coexist with a generated EHR in the main dataset. The completion audit verifies stage linkage, preserved requests and responses, and cohort counts.

Both presets request GPT-5.4 with reasoning effort `none` and a 10,000-token completion cap via Chat Completions Batch. The original [settings](configs/) retain batch sizes and retry limits. [Batch code](pipeline/batch.py) records uploads, submission attempts, responses, and hashes.

## Run locally

Run from this directory with Python 3.12. The project uses the standard library.

```text
python run.py prepare --source ../download_and_filtration/runs/parent/dataset --cohort parent --run-dir runs/parent
```

`prepare` writes the frozen inputs and Stage 1 request JSONL locally. Use `--cohort extension` with a separate run directory to use the November settings. For standalone JSONL, pass its path as `--source` and optionally pass `--metadata` with matching PMCID provenance.

Set `OPENAI_API_KEY` in your environment before submitting. `once` performs one submission and collection pass. `watch` repeats until completion or until a case requires attention. Both commands resume from saved receipts.

```text
python run.py once --run-dir runs/parent
python run.py watch --run-dir runs/parent
```

The main output is `dataset/constructed_ehrs.jsonl`. The same folder contains `all_input_statuses.jsonl`, `model_rejections.jsonl`, diagnosis and structure audit subsets, and the completion manifest. Raw model responses and attempt histories are in `batches/`. These are the constructed notes that feed the subsequent clinical error-detection and correction pipeline.

## Convert saved notes to the eleven-section format

[project_schema.py](project_schema.py) implements the manuscript's projection for saved June notes. It removes the dedicated procedure section and leaves the text of the retained sections as saved. It writes a separate JSONL file for this revision. For corrected notes, specify `--field generated_ehr_after_correction`. The release standardizes corrected notes after auditing. The top-level cohort runner writes these to `04_standardized/curated_ehrs.jsonl` for labeling and evaluation.

```text
python project_schema.py --input june_constructed_ehrs.jsonl --output june_eleven_section_ehrs.jsonl
```
