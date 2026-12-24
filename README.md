# EdgeCase-EHR

**[Open the full dataset on Hugging Face](https://huggingface.co/datasets/mikali/EdgeCase-EHR)** (4,831 encounters) | **[Browse the data files](https://huggingface.co/datasets/mikali/EdgeCase-EHR/tree/main/cohort)** | [How to load the data](#using-the-hugging-face-data)

*At the Edge of Medical Understanding: Benchmark for Prediction and Insight Generation on Anomalous Cases*

**EdgeCase-EHR** is a benchmark of 4,831 hospital encounters reconstructed from published case reports. It tests how well models predict outcomes from admission information and identify clinical insights in discharge summaries. **Case2EHR** is the pipeline that builds and checks the notes.

[Task definitions](task_labeling/README.md) | [Prediction prompts](zero_shot/README.md) | [Scoring](model_statistics/README.md)

Each dataset row cites its source by PubMed Central identifier (PMCID), title and authors. The datasets omit the article bodies and supporting quotation fields. The accompanying `credits.jsonl.gz` files record each article's copyright and license notices. See [sources and terms](TERMS.md) for details.

## Quick start

Use Python 3.12. Run the following from this directory in a fresh environment.

```text
python -m pip install -r requirements.txt
python verify_artifact.py
```

This offline test uses synthetic records and checks the pipeline from data preparation through scoring. It needs no credentials, GPU or study data. Look for `Offline artifact checks passed.`

## Sepsis prediction

**At admission**, the [forecasting prompt](zero_shot/prompts/sepsis.txt) asks whether the patient will have sepsis or septic shock during this hospitalization. The model sees eight admission sections and answers `1` for yes or `0` for no.

**At discharge**, the [labeling prompt](task_labeling/prompts/sepsis.txt) reads the full reconstructed note to determine the reference label. The history of present illness (HPI) determines whether the case is eligible for scoring.

| Reference label | Definition | Encounters |
| --- | --- | ---: |
| `1` | The note confirms sepsis or septic shock for this hospitalization and the HPI does not already establish the diagnosis. | 74 |
| `0` | The note does not confirm a current diagnosis. Infection alone, suspected or ruled-out sepsis, and prior episodes fall here. | 4,715 |
| `-1` | The HPI explicitly establishes sepsis or septic shock for this hospitalization. Exclude the encounter from scoring. | 42 |

Score the binary predictions on the **4,789 eligible encounters**. The reference depends on documented diagnosis, regardless of when symptoms began.

## Using the Hugging Face data

[Open the full dataset on Hugging Face](https://huggingface.co/datasets/mikali/EdgeCase-EHR) and download all 31 compressed JSONL files in the [`cohort` folder](https://huggingface.co/datasets/mikali/EdgeCase-EHR/tree/main/cohort). Together they contain 4,831 reconstructed notes and their task labels.

For the [1,722-encounter subset](https://huggingface.co/datasets/mikali/EdgeCase-EHR-BY-NC) selected by CC BY-NC source metadata, download the 11 files in [its separate `cohort` folder](https://huggingface.co/datasets/mikali/EdgeCase-EHR-BY-NC/tree/main/cohort). These encounters are already included in the full dataset.

Run this Python snippet from the repository root, adjusting the path to your local copy. It combines the compressed files and maps `case_report_pmcid` to the pipeline's `pmcid` field. Keep the resulting file and run directories outside version control.

```python
import gzip
import json
from pathlib import Path

parts = sorted(Path("path/to/cohort").glob("*.jsonl.gz"))
if not parts:
    raise FileNotFoundError("Check the path to the cohort directory")
with open("cohort.jsonl", "x", encoding="utf-8") as out:
    for part in parts:
        with gzip.open(part, "rt", encoding="utf-8") as rows:
            for line in rows:
                row = json.loads(line)
                row["pmcid"] = row.pop("case_report_pmcid")
                print(json.dumps(row, ensure_ascii=False), file=out)
```

The full `ehr` contains outcomes. Use the following offline command to prepare sepsis forecasts in a fresh directory. It extracts the eight admission sections and saves them to `runs/sepsis/inference/admission_notes.jsonl` for inspection.

```text
python zero_shot/run.py prepare --source cohort.jsonl --tasks sepsis --settings gpt-5.4:none --run-dir runs/sepsis
```

See the [forecasting guide](zero_shot/README.md) to run inference. Once forecasts are complete, score them against the labels in the same cohort.

```text
python model_statistics/run.py --references cohort.jsonl --forecasts runs/sepsis --output-dir runs/scores
```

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
| Validate on MIMIC-IV | [external_validation/](external_validation/README.md) | Cohort selection and discharge-note validation |

The stage guides link to the prompts used for each task. Model settings and output schemas are stored in JSON files.

To build a new cohort, follow the workflow below. To evaluate the existing cohort, start with the [Hugging Face instructions](#using-the-hugging-face-data).

## Reproduction workflow

### Build and verify an EHR cohort

[run_ehr.py](run_ehr.py) runs PMC acquisition, eligibility filtering, both EHR construction steps, and error detection, correction, and verification. This example covers November 23 through 30, 2026. It requires network access and `OPENAI_API_KEY` for new model batches. The dates are inclusive. Repeat the same command and directory to resume.

```text
python run_ehr.py run --cohort extension --start-date 2026-11-23 --end-date 2026-11-30 --run-dir runs/ehr-update
```

To check an existing run offline, use the command below. It verifies the three dataset manifests, file hashes, completion audits, and handoffs. The release file is `04_standardized/curated_ehrs.jsonl` inside the run directory. The November 23–30 wave contributes the final 26 of the 4,831 benchmark encounters.

```text
python run_ehr.py verify --run-dir runs/ehr-update
```

Prepare the parent and extension runs separately. Their configs preserve the recorded collection windows, prompts, and schema variants. The benchmark covers June 1 through November 30, 2026, inclusive. Use the frozen 4,831-PMCID roster for evaluating the paper. The acquisition presets cover a broader parent window and the extension through November 22. Use the explicit dates above for the final wave. Across the benchmark windows, 5,298 cleaned reports entered reconstruction, 5,234 yielded notes, 373 were excluded by the audit, 23 remained unresolved, and seven lacked complete ICD coding. Pass the standardized corrected notes to task labeling.

### Generate reference labels and run admission forecasts

From the repository root, use the standardized EHR export and a local terminology index. See [task labeling](task_labeling/README.md#icd-mapping-and-evidence) for the index inputs and build command. This example runs all reference tasks and all 12 admission forecast arms with the recorded GPT-5.4 setting. Use `OPENAI_API_KEY` for the OpenAI batches and ensure your account has access to the models used by [task labeling](task_labeling/README.md). The `watch` commands submit or resume paid batches.

```text
python task_labeling/run.py prepare --source runs/ehr-update/04_standardized --preset extension --icd-db path/to/index.sqlite --run-dir runs/labels
python task_labeling/run.py watch --run-dir runs/labels
python zero_shot/run.py prepare --source runs/labels/dataset --settings gpt-5.4:none --run-dir runs/admission
python zero_shot/run.py watch --provider openai --run-dir runs/admission
```

The label dataset contains the reference values and the corrected notes. Forecast preparation extracts the eight admission sections and uses the reference surgery label to route the conditional postoperative-day arm. The forecast export and its coverage manifest are under `runs/admission/results/`.

Use `python zero_shot/run.py list-settings` to see the 20 available [settings](zero_shot/configs/settings.json). The [model identifiers](zero_shot/configs/model_identifiers.json) link each setting to its response identifier or checkpoint. To run three settings together, use the following commands.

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
python model_statistics/run.py --references runs/labels/dataset --forecasts runs/admission --judges runs/diagnosis-judge --output-dir runs/paper-scores
```

Supply completed runs from the same cohort. The scorer checks manifests and reports missing predictions, unusable outputs and unresolved judgments. Use `--strict` to accept only outputs that passed the initial format checks.

For insight generation, `--tasks conclusions` uses the full corrected discharge note. The [reference insights](conclusion_labeling/README.md) come from the case reports. The [conclusion judge](judges/README.md) checks whether the model recovered each insight.

Use `--bootstrap` for the 50,000-replicate admission-level intervals in Appendix K.1. Supply the frozen admission views with `--admission-notes` for the temporal screen and sensitivity scores in Appendix K.2. See the [statistics instructions](model_statistics/README.md).

### Full-cohort checks

- **Sepsis.** GPT-6.2 Sol (medium) produced 53 true positives, 239 false positives and 21 false negatives. Positive-class F1 was 28.96% (95% interval 22.81 to 34.97%).
- **Any acute organ failure, Table 2.** There are 210 positives, 4,546 negatives and 75 exclusions. GPT-6.2 Sol (medium) yields 169 true positives, 754 false positives and 41 false negatives, or 29.83% positive-class F1. A positive component takes precedence over an excluded component.
- **Postoperative day, Table J.3.** Both arms score 923 known days. The full arm also scores 2,115 no-surgery encounters in its 3,038-case analysis. Unknown reference days are excluded.
- **Insight recovery.** The cohort contains 47,925 reference statements. Use the same set of cases for each model in a paired comparison.

## Fine-tune open models

The [fine-tuning stage](fine_tuning/README.md) trains one LoRA adapter per outer fold on all eleven admission prompts and compares the pooled out-of-fold forecasts with the same model's zero-shot run. It uses the baselines' five folds, so fine-tuned models, zero-shot models and TF-IDF are scored on the same notes. The paper's models are Qwen3.5-9B, Qwen3.5-27B and MedGemma 27B Text IT.

```text
python fine_tuning/run.py folds --cohort cohort.csv --out runs/ft/folds.csv
torchrun --standalone --nproc_per_node 2 fine_tuning/run.py train --cohort cohort.csv --folds runs/ft/folds.csv --fold 0 --model Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --lr 2e-4 --micro 4 --out runs/ft/sft_qwen3.5-9b_f0 --ckpt-dir scratch/sft_qwen3.5-9b_f0
```

The stage guide continues with inference, scoring, pooling, the Table 2 values, clinical matching of diagnoses, subsets and the November holdout.

## Analyze errors

The [error-analysis tools](error_analysis/README.md) check whether forecast errors are real errors or artifacts of the pipeline, the reference labels or the diagnosis judge:
- `outcomes` gives error statistics for several forecast sets.
- `typing` has an LLM type each diagnosis and ICD-10-CM error.
- `blinded` samples errors that only one of two settings made, for review without knowing the setting.
- `mechanics` checks finish reasons and token caps.

```text
python error_analysis/run.py blinded sample --cohort cohort.csv --first "astra=runs/gpt-6.2/results/forecasts.jsonl#gpt-6.2-astra:high" --second "sol=runs/gpt-6.2/results/forecasts.jsonl#gpt-6.2-sol:high" --out runs/errors/blinded
```

## External validation

The [external validation guide](external_validation/README.md) describes cohort selection, discharge-note recognition and scoring with separately authorized MIMIC-IV data. Scoring saved results requires matching prompt and cohort hashes.

## Inputs and compute

- The acquisition stage needs network access and pinned pandas. The offline smoke test uses the same pinned pandas dependency. The optional baseline and sensitivity analyses use [additional packages](baselines/requirements.txt). Building the clinical terminology index requires SQLite with FTS5 and the external terminology files. The [asset notes](TERMS.md) identify their sources and terms.
- Model-backed stages require access to the configured model and the corresponding API credential. Preparation is local. The stage READMEs describe commands that submit or resume paid jobs and where receipts are written. Use one writable output directory per run.
- Local forecasts need a supported Python and CUDA environment with sufficient GPU memory. They require PyTorch with BF16 support, Accelerate, and Transformers with Gemma 4 support. Checkpoint revisions, seeds, decoding options, and token caps are in the [settings](zero_shot/configs/settings.json). The local runner loads the recorded checkpoint in BF16. Device placement adapts to available GPUs.
- Fine-tuning needs two 48 GB GPUs for Qwen3.5-9B and four for the 27B models, plus vLLM for inference. The [stage guide](fine_tuning/README.md) lists the time per fold.
- Exact numerical replay uses the frozen cohort, model responses, accepted retries, and saved judge outputs. Fresh API runs can differ, and live PMC enumeration can change. The package supplies code and formulas. Case-level study data, raw responses, model weights, licensed terminology, and human annotations are external inputs.

## Build the software archive

```text
python build_submission.py --output ../acl_software.zip
```

The builder verifies the files listed in `SHA256SUMS` and packages them with fixed ZIP metadata. Update the manifest when you change the software or documentation. The archive contains no study records.
