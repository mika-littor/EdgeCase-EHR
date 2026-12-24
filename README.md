# EdgeCase-EHR

*At the Edge of Medical Understanding: Benchmark for Prediction and Insight Generation on Anomalous Cases*

Research software for the paper. The pipeline converts eligible PubMed Central case reports into structured discharge summaries and uses them to benchmark clinical outcome forecasting and insight generation.

- [Quick start](#quick-start) runs the offline smoke test.
- [Repository layout](#repository-layout) links to every stage and says what each needs.
- [Reproduction workflow](#reproduction-workflow) connects acquisition, reconstruction, correction, labeling, forecasting and judging.
- [Recalculate scores from saved outputs](#recalculate-scores-from-saved-outputs) reproduces the paper's tables from saved runs.
- [Fine-tune open models](#fine-tune-open-models) trains and scores the fine-tuned comparison models.
- [Analyze errors](#analyze-errors) checks whether forecast errors are real.
- [Inputs and compute](#inputs-and-compute) lists external data, credentials and compute requirements.

## Quick start

Use Python 3.12. Run the following from this directory in a fresh environment.

```text
python -m pip install -r requirements.txt
python verify_artifact.py
```

The smoke test uses an invented report and a cached empty search in a temporary directory. It exercises the EHR workflow through export and verifies that a changed export fails its integrity check. It checks XML normalization, request preparation, deterministic diagnosis labeling, fine-tuning targets, the error-analysis tools, and scoring using saved synthetic outcomes. It runs on a CPU and uses no API keys, model weights, or study data. Successful execution ends with `Offline artifact checks passed.`

## Repository layout

| Stage | Python entry point | Output |
| --- | --- | --- |
| Acquire and filter case reports | [download_and_filtration/run.py](download_and_filtration/run.py) · [Usage](download_and_filtration/README.md) | `dataset/case_reports.jsonl` and acquisition provenance |
| Construct discharge summaries | [ehr_creation/run.py](ehr_creation/run.py) · [Usage](ehr_creation/README.md) | `dataset/constructed_ehrs.jsonl` |
| Detect, correct, and verify errors | [error_pipeline/run.py](error_pipeline/run.py) · [Usage](error_pipeline/README.md) | `dataset/curated_ehrs.jsonl` |
| Run all EHR stages for a date range | [run_ehr.py](run_ehr.py) · [Usage](#build-and-verify-an-ehr-cohort) | `04_standardized/curated_ehrs.jsonl` |
| Generate discharge-derived task references | [task_labeling/run.py](task_labeling/run.py) · [Usage](task_labeling/README.md) | `dataset/task_labels.jsonl` and `dataset/cohort_labels.csv` |
| Run admission forecasts and discharge-note hypothesis extraction | [zero_shot/run.py](zero_shot/run.py) · [Usage](zero_shot/README.md) | `results/forecasts.jsonl` |
| Extract reference conclusions from full reports | [conclusion_labeling/run.py](conclusion_labeling/run.py) · [Usage](conclusion_labeling/README.md) | `results/findings.jsonl` |
| Judge textual diagnoses and conclusions | [judges/run.py](judges/run.py) · [Usage](judges/README.md) | `results/forecasts_judged.jsonl` and `results/metrics.json` |
| Fit admission baselines | [baselines/run.py](baselines/run.py) · [Usage](baselines/README.md) | JSON scores, fold assignments and thresholds |
| Fine-tune open models | [fine_tuning/run.py](fine_tuning/run.py) · [Usage](fine_tuning/README.md) | LoRA adapters, out-of-fold forecasts and paired comparisons |
| Analyze forecast errors | [error_analysis/run.py](error_analysis/run.py) · [Usage](error_analysis/README.md) | Error statistics, LLM error types and blinded review samples |
| Recalculate benchmark statistics | [model_statistics/run.py](model_statistics/run.py) · [Usage](model_statistics/README.md) | `per_model.csv` and `per_model.json` |
| Validate on MIMIC-IV | [external_validation/](external_validation/README.md) | Cohort selection and scores for Tables F.4 and G.1 |

Prompts are stored as plain text or YAML so reviewers can inspect the exact model inputs. JSON files hold settings and schemas. The executable workflow is Python.

The runners accept new cohorts in the same case-report and EHR schemas. They take input files, run directories and local assets as arguments. The examples use the study settings for replay. The stage guides describe the input fields and where to set date ranges, model settings, folds and sample sizes.

| Goal | Inputs and runtime |
| --- | --- |
| Check the software offline | Python 3.12, the pinned packages in requirements.txt and the invented examples in verify_artifact.py |
| Recompute benchmark scores | Saved labels, forecasts and judge outputs, with NumPy for bootstrap intervals and SciPy for the diagnosis rank correlation |
| Fit supervised baselines or run ICD retrieval | Admission views and references, pinned packages in baselines/requirements.txt, and local SapBERT files for retrieval |
| Fine-tune open models | Admission views and references, pinned packages in fine_tuning/requirements.txt, and CUDA GPUs with 48 GB each |
| Analyze errors | Saved forecasts and judge outputs; `OPENAI_API_KEY` only to send LLM error-typing requests |
| Regenerate model outputs | The configured model and provider access, or the local checkpoint and compatible GPU runtime described in the stage guide |

## Reproduction workflow

### Build and verify an EHR cohort

[run_ehr.py](run_ehr.py) runs PMC acquisition, eligibility filtering, both EHR construction steps, and error detection, correction, and verification. From the supplement root, the following command reproduces the procedure used for the November 23–30 update. It requires network access and `OPENAI_API_KEY` for new model batches. The dates are inclusive. Repeat the same command and directory to resume.

```text
python run_ehr.py run --cohort extension --start-date 2026-11-23 --end-date 2026-11-30 --run-dir runs/ehr-update
```

To check an existing run offline, use the command below. It verifies the three dataset manifests, file hashes, completion audits, and handoffs. The release file is `04_standardized/curated_ehrs.jsonl` inside the run directory. The November 23–30 wave contributes the final 26 of the 4,831 benchmark encounters. Runs created with older software can still verify their three stage exports. Rerun the original build command to add the standardized release file.

```text
python run_ehr.py verify --run-dir runs/ehr-update
```

Prepare the parent and extension runs separately. Their configs preserve the recorded collection windows, prompts, and schema variants. The benchmark covers June 1 through November 30, 2026, inclusive. Use the frozen 4,831-PMCID roster for evaluating the paper. The historical acquisition presets cover a broader parent window and the extension through November 22. Use the explicit dates above for the final wave. Across the benchmark windows, 5,298 cleaned reports entered reconstruction, 5,234 yielded notes, 373 were excluded by the audit, 23 remained unresolved, and seven lacked complete ICD coding. Pass the standardized corrected notes to task labeling.

### Generate reference labels and run admission forecasts

From the repository root, use the standardized EHR export and a local terminology index. See [task labeling](task_labeling/README.md#icd-mapping-and-evidence) for the index inputs and build command. This example runs all reference tasks and all 12 admission forecast arms with the recorded GPT-5.4 setting. Use `OPENAI_API_KEY` for the OpenAI batches and ensure your account has access to the models used by [task labeling](task_labeling/README.md). The `watch` commands submit or resume paid batches.

```text
python task_labeling/run.py prepare --source runs/ehr-update/04_standardized --preset extension --icd-db path/to/index.sqlite --run-dir runs/labels
python task_labeling/run.py watch --run-dir runs/labels
python zero_shot/run.py prepare --source runs/labels/dataset --settings gpt-5.4:none --run-dir runs/admission
python zero_shot/run.py watch --provider openai --run-dir runs/admission
```

The label dataset contains the reference values and the corrected notes. Forecast preparation extracts the eight admission sections and uses the reference surgery label to route the conditional postoperative-day arm. The forecast export and its coverage manifest are under `runs/admission/results/`.

[settings.json](zero_shot/configs/settings.json) records 20 settings. `python zero_shot/run.py list-settings` prints them, and `--settings` accepts any of them. For example, the three GPT-6.2 settings added in December run together:

```text
python zero_shot/run.py prepare --source runs/labels/dataset --settings gpt-6.2-sol:high gpt-6.2-astra:low gpt-6.2-astra:high --run-dir runs/gpt-6.2
python zero_shot/run.py watch --provider openai --run-dir runs/gpt-6.2
```

### Judge diagnoses and conclusions

Free-text diagnoses and discharge-note conclusions are scored by model judges. The [judge guide](judges/README.md) covers the two-stage diagnosis judge and the per-reference conclusion judge. Preparation is offline, and `watch` submits paid batches.

```text
python judges/run.py prepare --protocol diagnosis --forecasts runs/admission --references runs/labels/dataset --run-dir runs/diagnosis-judge
python judges/run.py watch --run-dir runs/diagnosis-judge
python judges/run.py evaluate --run-dir runs/diagnosis-judge
```

## Recalculate scores from saved outputs

```text
python model_statistics/run.py --references path/to/cohort.csv --hpi-labels path/to/revised-hpi-labels.csv --sepsis-labels path/to/r4.csv --forecasts runs/admission runs/conclusions --sepsis-forecasts runs/s3 --judges runs/diagnosis-judge runs/conclusion-judge --output-dir runs/paper-scores
```

Paths in this example refer to your completed runs. Provide only the forecast arms and judge outputs you have. The statistics runner verifies available manifests and reports missing, unusable, and unresolved records. The binary results, ICD categories, exact-name diagnosis results, both POD arms, and judge metrics each retain their paper denominators. Set `--strict` to omit presentation recovery. The default 12 admission arms include a separate pooled organ-failure prompt. The conclusions forecast uses `--tasks conclusions` and takes the corrected discharge note. The matching references come from full-report clinical-course extraction. Run `judges/run.py prepare --protocol conclusions` for the per-reference binary judge. Use the 17 original settings together to reproduce the common-cohort comparison in Table N.1.

Use `--bootstrap` for the 50,000-replicate admission-level intervals in Appendix K.1. Supply the frozen admission views with `--admission-notes` for the temporal screen and sensitivity scores in Appendix K.2. See the [statistics instructions](model_statistics/README.md).

The manuscript's `sdbench_diagnosis_pair_discharge_ehr.yaml` is included as [diagnosis_pair_discharge_ehr.yaml](judges/prompts/diagnosis_pair_discharge_ehr.yaml).

### Benchmark cross-check

When scoring the original November 30 cohort CSV, supply the accompanying revised explicit-HPI labels with `--hpi-labels path/to/revised-hpi-labels.csv`. The scorer reconciles all five revised labels by PMCID and rebuilds the pooled reference. If the five-label export predates R.4, apply the later standalone sepsis file with `--sepsis-labels`. A fresh task-labeling export already contains these labels.

- **Revised sepsis.** Of 4,831 notes, 74 are positive, 4,715 negative and 42 excluded. GPT-6.2 Sol (medium) had 53 TP, 239 FP and 21 FN. F1 was 28.96% (95% interval 22.81–34.97%) overall and 27.61% on unflagged notes.
- **Any AOF, Table 2.** There are 210 positives, 4,546 negatives and 75 exclusions. GPT-6.2 Sol (medium) yields 169 TP, 754 FP and 41 FN, or 29.83% positive-class F1. Seven cases with both a positive and an excluded component count as positive.
- **Postoperative day, Table J.3.** Both arms score 923 known days. The full arm also scores 2,115 no-surgery encounters in its 3,038-case analysis. Unknown reference days are excluded.
- **Insight recovery, Table N.1.** The full cohort contains 47,925 reference statements. Across the 17 original settings, 82,114 usable lists recover 322,609 of 814,601 reference instances. The common cohort has 4,818 cases and 47,801 references per setting. Claude Opus 4.7 (off) recovers 47.32% on that cohort.
- **Insight recovery for the December settings.** On the same 4,818 cases and 47,801 references, GPT-6.2 Sol (high) recovers 41.43%, GPT-6.2 Astra (low) 39.69% and GPT-6.2 Astra (high) 41.69%.

## Fine-tune open models

The [fine-tuning stage](fine_tuning/README.md) trains one LoRA adapter per outer fold on all eleven admission prompts and compares the pooled out-of-fold forecasts with the same model's zero-shot run. It uses the baselines' five folds, so fine-tuned models, zero-shot models and TF-IDF are scored on the same notes. The paper's models are Qwen3.5-9B, Qwen3.5-27B and MedGemma 27B Text IT.

```text
python fine_tuning/run.py folds --cohort cohort.csv --out runs/ft/folds.csv
torchrun --standalone --nproc_per_node 2 fine_tuning/run.py train --cohort cohort.csv --folds runs/ft/folds.csv --fold 0 --model Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --lr 2e-4 --micro 4 --out runs/ft/sft_qwen3.5-9b_f0 --ckpt-dir scratch/sft_qwen3.5-9b_f0
```

The stage guide continues with inference, scoring, pooling, the Table 2 values, clinical matching of diagnoses, subsets and the November holdout.

## Analyze errors

The [error-analysis tools](error_analysis/README.md) check whether forecast errors are real errors or artifacts of the pipeline, the reference labels or the diagnosis judge:
- `outcomes` gives error statistics for several forecast sets;
- `typing` has an LLM type each diagnosis and ICD-10-CM error;
- `blinded` samples errors that only one of two settings made, for review without knowing the setting;
- `mechanics` checks finish reasons and token caps.

```text
python error_analysis/run.py blinded sample --cohort cohort.csv --first "astra=runs/gpt-6.2/results/forecasts.jsonl#gpt-6.2-astra:high" --second "sol=runs/gpt-6.2/results/forecasts.jsonl#gpt-6.2-sol:high" --out runs/errors/blinded
```

## External validation

The [MIMIC-IV validation runners](external_validation/README.md) reproduce cohort selection and scoring for Tables F.4 and G.1 with separately authorized MIMIC-IV data.

## Inputs and compute

- The acquisition stage needs network access and pinned pandas. The core offline smoke test needs no additional dependencies. The optional baseline and sensitivity analyses use [additional packages](baselines/requirements.txt). Building the clinical terminology index requires SQLite with FTS5 and the external terminology files. The [asset notes](TERMS.md) identify their sources and terms.
- Model-backed stages require access to the configured model and the corresponding API credential. Preparation is local. The stage READMEs describe commands that submit or resume paid jobs and where receipts are written. Use one writable output directory per run.
- Local forecasts need a supported Python and CUDA environment with sufficient GPU memory. They require PyTorch with BF16 support, Accelerate, and Transformers with Gemma 4 support. Checkpoint revisions, seeds, decoding options, and token caps are in the [settings](zero_shot/configs/settings.json). The local runner loads the recorded checkpoint in BF16. Device placement adapts to available GPUs.
- Fine-tuning needs two 48 GB GPUs for Qwen3.5-9B and four for the 27B models, plus vLLM for inference. The [stage guide](fine_tuning/README.md) lists the time per fold.
- Exact numerical replay uses the frozen cohort, model responses, accepted retries, and saved judge outputs. Fresh API runs can differ, and live PMC enumeration can change. The package supplies code and formulas. Case-level study data, raw responses, model weights, licensed terminology, and human annotations are external inputs.

## December reviewer analyses

The revised [R.4 reference](task_labeling/prompts/sepsis.txt) counts an explicitly confirmed current sepsis or septic shock diagnosis when the HPI does not already establish it. Onset after arrival is no longer required. An established current diagnosis in the HPI is excluded. The [S3 admission forecast](zero_shot/prompts/sepsis.txt) asks about the same hospitalization. To prepare a new run, use a fresh directory.

```text
python zero_shot/run.py prepare --source cohort.csv --tasks sepsis --settings all --run-dir runs/s3
```

Preparation is offline. For saved outputs, follow the [statistics instructions](model_statistics/README.md) to replace the earlier sepsis arm, reproduce the temporal and admission-cue splits, and score capped insight lists. The [baseline guide](baselines/README.md) covers the five-fold fits, November holdout, paired intervals, ICD retrieval and admission-copy checks. [Model identifiers](zero_shot/configs/model_identifiers.json) connect each of the 20 request settings to the observed response identifier or checkpoint revision.

## Build the software archive

```text
python build_submission.py --output ../acl_software.zip
```

The builder packages the reviewed paths listed in `SHA256SUMS`, covering source, documentation, prompts, configs, and the smoke test. It verifies the checksums before packaging and writes fixed ZIP metadata. After editing a listed file, or adding one, update its line in `SHA256SUMS`. For two-way anonymized review, submit the source ZIP without Git metadata. Package any authorized data supplement in its own archive. Any repository link in the review submission must be anonymized. [ACL Rolling Review supplementary-material guidance](https://aclrollingreview.org/cfp#optional-supplementary-materials-appendices-software-and-data) · [Responsible NLP checklist](https://aclrollingreview.org/responsibleNLPresearch/)
