# EdgeCase-EHR

**[Open the full dataset on Hugging Face](https://huggingface.co/datasets/mikali/EdgeCase-EHR)** · [Browse the data files](https://huggingface.co/datasets/mikali/EdgeCase-EHR/tree/main/cohort) · [Load the data](#using-the-hugging-face-data)

*At the Edge of Medical Understanding: Benchmark for Prediction and Insight Generation on Anomalous Cases*

EdgeCase-EHR contains **hospital encounters reconstructed from published case reports**. Each encounter pairs a discharge summary with clinical labels and reference insights. We also include code for **continually updating the data as more published case reports come out**.

| Question | What the model sees | What the evaluation uses |
| --- | --- | --- |
| [What can a model predict at admission?](#admission-forecasting) | Eight admission sections of the reconstructed note | Outcomes, discharge diagnoses, ICD-10-CM categories and postoperative timing derived from the discharge note |
| [What insights can a model draw from the hospital course?](#clinical-insight-generation) | The full reconstructed discharge summary | 47,925 reference statements extracted from the source reports |

Use the [Hugging Face snapshot](#using-the-hugging-face-data) to evaluate a model on the study cohort. To [build a new cohort](#build-a-new-cohort), use **Case2EHR**, the pipeline that selects case reports, reconstructs discharge summaries and checks them against the source text.

[Task definitions](task_labeling/README.md) · [Forecasting prompts](zero_shot/prompts/) · [Score your own model](#score-predictions-from-your-own-model) · [Reproduce the study](#reproducing-the-study)

## Quick start

From the repository root, install the core dependencies in a fresh **Python 3.12** environment and run the offline test.

```bash
python -m pip install -r requirements.txt
python verify_artifact.py
```

The test checks request preparation, scoring and file integrity using synthetic records. It needs no dataset, API credentials or GPU. A successful run ends with `Offline artifact checks passed.`

## Using the Hugging Face data

The snapshot covers case reports first published **June 1 through November 30, 2026, inclusive**. These are publication dates. The hospital stays may have occurred earlier. Each row represents one encounter and cites the source by PubMed Central identifier (PMCID), title and authors.

| Choose one dataset | Encounters | Compressed JSONL files |
| --- | ---: | --- |
| [Full benchmark](https://huggingface.co/datasets/mikali/EdgeCase-EHR) | 4,831 | [31 files](https://huggingface.co/datasets/mikali/EdgeCase-EHR/tree/main/cohort) |
| [Subset selected by the CC BY-NC designation in source metadata](https://huggingface.co/datasets/mikali/EdgeCase-EHR-BY-NC) | 1,722 | [11 files](https://huggingface.co/datasets/mikali/EdgeCase-EHR-BY-NC/tree/main/cohort) |

The full benchmark includes every encounter in the subset. Keep the two downloads separate. Each dataset omits article bodies and supporting quotation fields. Its `credits.jsonl.gz` file links to the articles and records their individual copyright and license notices. See [sources and terms](TERMS.md).

### Download the cohort

Save the compressed files from one dataset in `runs/data/cohort/`. To download the full cohort in one command, install the optional [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli). For a private dataset, first run `hf auth login` with an account that has access.

```bash
hf download mikali/EdgeCase-EHR --repo-type dataset --include "cohort/*.jsonl.gz" --local-dir runs/data
```

### Prepare the input file

Run this Python snippet from the repository root. It checks for missing or duplicate cases, maps `case_report_pmcid` to `pmcid`, exposes the reference `statements` for the insight judge and derives the three-character ICD categories used in fine-tuning. It creates `cohort.jsonl` and leaves the downloaded files intact.

```python
import gzip
import json
from pathlib import Path

from task_labeling.pipeline.dataset import icd_category

parts = sorted(Path("runs/data/cohort").glob("*.jsonl.gz"))
expected = {31: 4831, 11: 1722}.get(len(parts))
if expected is None:
    raise ValueError("Download all files from one cohort folder.")

rows = []
for part in parts:
    with gzip.open(part, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            row["pmcid"] = row.pop("case_report_pmcid")
            row["statements"] = row["report_conclusions"]["statements"]
            row["icd_10_cm_categories"] = sorted(
                {icd_category(code) for code in row["icd_10_cm_codes"]}
            )
            rows.append(row)

if len(rows) != expected or len({r["pmcid"] for r in rows}) != expected:
    raise ValueError("Check the download for missing or repeated encounters.")

with open("cohort.jsonl", "x", encoding="utf-8") as out:
    for row in rows:
        print(json.dumps(row, ensure_ascii=False), file=out)
print(f"Wrote {len(rows):,} encounters to cohort.jsonl")
```

For the full dataset, expect `Wrote 4,831 encounters to cohort.jsonl`. The script stops if `cohort.jsonl` already exists. Git ignores this file and `runs/`.

## Admission forecasting

[Sepsis example](#sepsis-prediction) · [All admission tasks](#admission-task-reference) · [Score your own model](#score-predictions-from-your-own-model)

**The full `ehr` field contains outcomes.** The [forecasting code](zero_shot/pipeline/inputs.py) extracts allergies, chief complaint, history of present illness (HPI), past medical history, social history, family history, physical exam and medications on admission. It uses section boundaries, so a later event mentioned inside one of these sections can still appear in the input.

### Sepsis prediction

The [forecasting prompt](zero_shot/prompts/sepsis.txt) asks whether the patient will have sepsis or septic shock during this hospitalization. It accepts `1` for yes and `0` for no. The [labeling prompt](task_labeling/prompts/sepsis.txt) reads the full discharge note to establish the reference.

| Reference | Meaning | Full cohort |
| --- | --- | ---: |
| `1` | The note confirms sepsis or septic shock for this stay and the HPI does not already establish it. | 74 |
| `0` | There is no confirmed current diagnosis. This includes infection alone, suspected or ruled-out sepsis, and prior episodes. | 4,715 |
| `-1` | The HPI explicitly establishes the current diagnosis. The scorer excludes the encounter. | 42 |

**Prepare requests offline.** For the full cohort, expect 4,831 requests. Scoring excludes the 42 cases labeled `-1`, leaving **4,789 eligible encounters**.

```bash
python zero_shot/run.py prepare --source cohort.jsonl --tasks sepsis --settings gpt-5.4:none --run-dir runs/sepsis
```

Inspect `admission_notes.jsonl` and `projection_flags.json` under `runs/sepsis/inference/`. The flags identify missing or duplicated headings. Preparation also saves the prompt and request hashes. Use a fresh run directory whenever you change the data, tasks or settings.

**Run inference if needed.** The next command sends the prepared requests to OpenAI and can incur charges. It requires `OPENAI_API_KEY` and access to the selected model. Repeat it with the same run directory to resume collection. See the [forecasting guide](zero_shot/README.md) for Anthropic and local GPU runs.

```bash
python zero_shot/run.py watch --provider openai --run-dir runs/sepsis
```

**Score completed predictions offline.** Check that `runs/sepsis/results/manifest.json` shows `"complete": true`. The predictions are in `results/forecasts.jsonl` under the same run directory.

```bash
python model_statistics/run.py --references cohort.jsonl --forecasts runs/sepsis --output-dir runs/scores
```

Open `runs/scores/per_model.csv` for the results or `per_model.json` for the scores and input hashes. Check `eligible`, `usable`, `missing` and `invalid` alongside F1. A completed run can still contain unusable predictions.

### Admission task reference

A new run without `--tasks` prepares all 12 admission tasks. To select several, list them after one flag, for example `--tasks mortality major_surgery sepsis`. Use `python zero_shot/run.py list-settings` to see the 20 [model settings](zero_shot/configs/settings.json) and their providers.

| Task names | What is scored |
| --- | --- |
| `mortality`, `major_surgery` | In-hospital death and qualifying operating-room surgery |
| `sepsis`, `ahf`, `ali`, `aki`, `alf` | Sepsis or septic shock, acute heart failure, acute lung injury, acute kidney injury and acute liver failure. Each task excludes its own `-1` references. |
| `aof` | [Any acute organ failure](zero_shot/prompts/aof.txt). The model answers a separate question. The reference is positive if any component is positive, negative if all four are negative and excluded otherwise. |
| `diagnosis_text`, `icd_codes` | Discharge diagnosis names and three-character ICD-10-CM categories. The scorer checks normalized names and code sets. The [diagnosis judge](judges/README.md) evaluates clinical equivalence. |
| `pod_all`, `pod_positive` | Postoperative day of discharge, with surgery on day zero. Both use the [same prompt](zero_shot/prompts/pod.txt). The second runs only on encounters with a reference surgery label of `1`. Unknown intervals are excluded from scoring. |

### Score predictions from your own model

The scorer also accepts a JSONL file with one prediction per case, task, model and setting. Use the PMCID from each input row. For example, a negative sepsis prediction has this format.

```json
{"pmcid":"PMC1234567","model":"my-model","effort":"none","task":"sepsis","valid_output":true,"parsed_prediction":0}
```

Save your rows in `runs/predictions.jsonl` using actual cohort PMCIDs. Set `valid_output` to `false` for unusable responses. The `--strict` flag disables the scorer's attempts to recover malformed predictions.

```bash
python model_statistics/run.py --references cohort.jsonl --forecasts runs/predictions.jsonl --strict --output-dir runs/my-scores
```

## Clinical insight generation

The [insight prompt](zero_shot/prompts/conclusions.txt) asks the model to identify clinical implications, hypotheses and research questions supported by the full discharge note. The [reference extraction prompt](conclusion_labeling/prompts/clinical_course.txt) uses the source report. The model receives only the reconstructed note.

Prepare the requests offline and inspect `runs/insights/inference/discharge_notes.jsonl`.

```bash
python zero_shot/run.py prepare --source cohort.jsonl --tasks conclusions --settings gpt-5.4:none --run-dir runs/insights
```

The two `watch` commands below submit paid OpenAI batches. The first generates insights. Once it finishes, the [judge](judges/README.md) checks each reference statement against the generated list. Scoring the forecasts alone reports generation coverage. Include the completed judge run to measure how many reference insights the model recovered.

```bash
python zero_shot/run.py watch --provider openai --run-dir runs/insights
python judges/run.py prepare --protocol conclusions --forecasts runs/insights --references cohort.jsonl --run-dir runs/insight-judge
python judges/run.py watch --run-dir runs/insight-judge
python model_statistics/run.py --references cohort.jsonl --forecasts runs/insights --judges runs/insight-judge --output-dir runs/insight-scores
```

## Build a new cohort

[Case2EHR](run_ehr.py) runs three stages in sequence. It [selects case reports](download_and_filtration/README.md), [reconstructs discharge summaries](ehr_creation/README.md) and [checks and corrects the notes](error_pipeline/README.md). Reference labeling follows these stages.

The following example selects reports first published November 23–30, 2026. This window contributed 26 encounters to the full benchmark. The `run` command accesses PMC and submits paid batches using `OPENAI_API_KEY`. Repeat it with the same arguments to resume. The `verify` command checks saved files and handoffs offline.

```bash
python run_ehr.py run --cohort extension --start-date 2026-11-23 --end-date 2026-11-30 --run-dir runs/ehr
python run_ehr.py verify --run-dir runs/ehr
```

The corrected notes are in `runs/ehr/04_standardized/curated_ehrs.jsonl`. For example, prepare the sepsis reference labels locally, then submit the paid labeling batch with `watch`.

```bash
python task_labeling/run.py prepare --source runs/ehr/04_standardized --tasks sepsis --preset extension --run-dir runs/labels
python task_labeling/run.py watch --run-dir runs/labels
```

Once labeling completes, use `runs/labels/dataset` in place of `cohort.jsonl` for sepsis prediction and scoring. To generate all reference labels, follow the [task labeling guide](task_labeling/README.md). ICD mapping requires a [local terminology index](task_labeling/README.md#icd-mapping-and-evidence). To derive reference insights for a new cohort, [normalize the full source reports](conclusion_labeling/README.md) and run clinical-course extraction.

## Reproducing the study

Use the fixed Hugging Face cohort for comparisons. Live PMC searches can return different article versions. Exact numerical reproduction also depends on the saved model responses and judge decisions, which are separate from the dataset. The [model identifiers](zero_shot/configs/model_identifiers.json) connect the requested settings to response identifiers and local checkpoints.

| Goal | Where to start |
| --- | --- |
| Compare results across models | [Statistics](model_statistics/README.md) covers task denominators, bootstrap intervals and sensitivity analyses. |
| Fit supervised baselines | [Baselines](baselines/README.md) covers five-fold evaluation, the November holdout and paired comparisons. |
| Fine-tune open models | [Fine-tuning](fine_tuning/README.md) uses the same folds for LoRA training and out-of-fold evaluation. |
| Investigate errors | [Error analysis](error_analysis/README.md) covers output formatting, blinded review and diagnosis or coding errors. |
| Validate against MIMIC-IV | [External validation](external_validation/README.md) requires separately authorized MIMIC-IV and MIMIC-IV-Note records. |

The optional training, baseline and validation workflows have their own dependencies. Use the environments in their respective guides.

<details>
<summary>Full-cohort checks and software archive</summary>

- **Sepsis** has 74 positives, 4,715 negatives and 42 exclusions. GPT-6.2 Sol (medium) had 53 true positives, 239 false positives and 21 false negatives, for a positive-class F1 of 28.96%.
- **Any acute organ failure** has 210 positives, 4,546 negatives and 75 exclusions. GPT-6.2 Sol (medium) had 169 true positives, 754 false positives and 41 false negatives, for a positive-class F1 of 29.83%.
- **Postoperative timing** is known for 923 encounters. The all-case analysis also includes 2,115 encounters without qualifying surgery. The 1,793 unknown intervals are excluded.

Run `python build_submission.py --output ../EdgeCase-EHR.zip` to verify the checksums in `SHA256SUMS` and package the listed software files. The archive excludes study records and run outputs.

</details>
