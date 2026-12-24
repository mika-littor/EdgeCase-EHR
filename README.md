# EdgeCase-EHR

**At the Edge of Medical Understanding: Benchmark for Prediction and Insight Generation on Anomalous Cases**

Mika Littor<sup>1</sup>, Aakanksha Naik<sup>2</sup>, Eric Horvitz<sup>3</sup>, Tom Hope<sup>1,2</sup>

<sup>1</sup>The Hebrew University of Jerusalem, <sup>2</sup>Allen Institute for AI (Ai2), <sup>3</sup>Microsoft

**[Paper](https://arxiv.org/abs/PLACEHOLDER)** | **[Project page](https://tomhoper.github.io/edgecase-ehr/)** | **[Dataset](https://huggingface.co/datasets/mikali/EdgeCase-EHR)** | **[Citation](#citation)**

<p align="center">
  <img src="figures/figure1.png" width="620" alt="New case reports lie at the edge of clinical understanding. Case2EHR converts them into a knowledge base of EHR-style notes, outcomes and authors' insights, which is used to train and evaluate LLMs on outcome prediction and insight generation.">
</p>
<p align="center"><em>New case reports document anomalies at the edge of clinical understanding. We convert them into EdgeCase-EHR for training and evaluating LLMs.</em></p>

EdgeCase-EHR contains **hospital encounters reconstructed from published case reports**. Each encounter pairs an EHR-style note with outcome labels and the authors' insights. We also include code for **continually updating the data as more published case reports come out**.

| Task | What the model sees | What the evaluation uses |
| --- | --- | --- |
| [Admission-time outcome prediction](#admission-time-outcome-prediction) | The admission note, made of the eight sections known at admission | Outcome labels, discharge diagnoses, ICD-10-CM categories and postoperative length of stay, all derived from the complete note |
| [Insight generation](#insight-generation) | The complete note, through discharge | 47,925 reference insights extracted from the source reports |

Use the [Hugging Face snapshot](#using-the-hugging-face-data) to evaluate a model on the study cohort. To [build a new cohort](#build-a-new-cohort), use **Case2EHR**, the pipeline that selects case reports, reconstructs EHR-style notes and checks them against the source text.

## Quick start

Work from the repository root in a fresh **Python 3.12** environment. Install the core dependencies and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli).

```bash
python -m pip install -r requirements.txt huggingface_hub
```

Download the cohort and prepare the input file for the tasks. If the dataset is private, first run `hf auth login` with an account that has access.

```bash
hf download mikali/EdgeCase-EHR --repo-type dataset --include "cohort/*.jsonl.gz" --local-dir runs/data
python prepare_cohort.py
```

The last command prints `Wrote 4,831 encounters to cohort.jsonl`. Then look at one case, for example the *Shewanella* peritonitis case from the paper.

```bash
python prepare_cohort.py --show PMC13380491
```

This prints the EHR-style note, the labels with the other fields of the record, and the authors' insights. Any other PMCID in the cohort works the same way.

To check the installation without the dataset, API credentials or a GPU, run `python verify_artifact.py`. It tests request preparation, scoring and file integrity on synthetic records and ends with `Offline artifact checks passed.`

## Using the Hugging Face data

The snapshot covers case reports first published **June 1 through November 30, 2026, inclusive**. These are publication dates. The hospital stays may have occurred earlier. Each row represents one encounter and cites the source by PubMed Central identifier (PMCID), title and authors.

| Choose one dataset | Encounters | Compressed JSONL files |
| --- | ---: | --- |
| [Full benchmark](https://huggingface.co/datasets/mikali/EdgeCase-EHR) | 4,831 | [31 files](https://huggingface.co/datasets/mikali/EdgeCase-EHR/tree/main/cohort) |
| [Subset selected by the CC BY-NC designation in source metadata](https://huggingface.co/datasets/mikali/EdgeCase-EHR-BY-NC) | 1,722 | [11 files](https://huggingface.co/datasets/mikali/EdgeCase-EHR-BY-NC/tree/main/cohort) |

The full benchmark includes every encounter in the subset. Keep the two downloads separate. Each dataset omits article bodies and supporting quotation fields. Its `credits.jsonl.gz` file links to the articles and records their individual copyright and license notices. See [sources and terms](TERMS.md).

[prepare_cohort.py](prepare_cohort.py) reads the compressed files in `runs/data/cohort/` and writes `cohort.jsonl`. It checks for missing or duplicate cases, maps `case_report_pmcid` to `pmcid`, exposes the reference insights as `statements` and derives the three-character ICD-10-CM categories used in fine-tuning. The downloaded files stay intact, and the script stops if `cohort.jsonl` already exists. Git ignores `cohort.jsonl` and `runs/`.

To use the subset, download it to its own folder and give the prepared file its own name.

```bash
hf download mikali/EdgeCase-EHR-BY-NC --repo-type dataset --include "cohort/*.jsonl.gz" --local-dir runs/data-by-nc
python prepare_cohort.py --data runs/data-by-nc/cohort --cohort runs/cohort_by_nc.jsonl
```

### Names in the code

The code uses shorter names for some of the paper's terms.

| Paper | Code |
| --- | --- |
| Insight generation | `conclusions` task and judge protocol |
| Reference insights | `statements`, taken from `report_conclusions` |
| Operating-room surgery | `major_surgery` |
| Postoperative length of stay (LOS) | `pod_all` and `pod_positive`, for postoperative day of discharge |
| Any acute organ failure (Any AOF) | `aof` |
| Outcome predictions | `forecasts.jsonl` and the `--forecasts` option |

## Admission-time outcome prediction

**The full `ehr` field contains outcomes.** The [input code](zero_shot/pipeline/inputs.py) builds the admission note from allergies, chief complaint, history of present illness (HPI), past medical history, social history, family history, physical exam and medications on admission. It uses section boundaries, so a later event mentioned inside one of these sections can still appear in the input.

### Sepsis prediction

The [prediction prompt](zero_shot/prompts/sepsis.txt) asks whether the patient will have sepsis or septic shock during this hospitalization. It accepts `1` for yes and `0` for no. The [labeling prompt](task_labeling/prompts/sepsis.txt) reads the complete note to establish the reference label.

| Reference label | Meaning | Full cohort |
| --- | --- | ---: |
| `1` | The note confirms sepsis or septic shock for this stay and the HPI does not already establish it. | 74 |
| `0` | There is no confirmed current diagnosis. This includes infection alone, suspected or ruled-out sepsis, and prior episodes. | 4,715 |
| `-1` | The HPI explicitly establishes the current diagnosis (HPI exclusion). The scorer excludes the encounter. | 42 |

**Prepare requests offline.** For the full cohort, expect 4,831 requests. Scoring excludes the 42 cases labeled `-1`, leaving **4,789 eligible encounters**.

```bash
python zero_shot/run.py prepare --source cohort.jsonl --tasks sepsis --settings gpt-5.4:none --run-dir runs/sepsis
```

Inspect `admission_notes.jsonl` and `projection_flags.json` under `runs/sepsis/inference/`. The flags identify missing or duplicated headings. Preparation also saves the prompt and request hashes. Use a fresh run directory whenever you change the data, tasks or settings.

**Run inference if needed.** The next command sends the prepared requests to OpenAI and can incur charges. It requires `OPENAI_API_KEY` and access to the selected model. Repeat it with the same run directory to resume collection. See the [zero-shot guide](zero_shot/README.md) for Anthropic and local GPU runs.

```bash
python zero_shot/run.py watch --provider openai --run-dir runs/sepsis
```

**Score completed predictions offline.** Check that `runs/sepsis/results/manifest.json` shows `"complete": true`. The predictions are in `results/forecasts.jsonl` under the same run directory.

```bash
python model_statistics/run.py --references cohort.jsonl --forecasts runs/sepsis --output-dir runs/scores
```

Open `runs/scores/per_model.csv` for the results or `per_model.json` for the scores and input hashes. Check `eligible`, `usable`, `missing` and `invalid` alongside F1. A completed run can still contain unusable predictions.

### Outcome reference

A new run without `--tasks` prepares all 12 admission tasks. To select several, list them after one flag, for example `--tasks mortality major_surgery sepsis`. Use `python zero_shot/run.py list-settings` to see the recorded [model settings](zero_shot/configs/settings.json) and their providers.

| Task names | What is scored |
| --- | --- |
| `mortality`, `major_surgery` | In-hospital mortality and operating-room surgery |
| `sepsis`, `ahf`, `ali`, `aki`, `alf` | Sepsis or septic shock, acute heart failure, acute lung injury, acute kidney injury and acute liver failure. Each task excludes its own `-1` references. |
| `aof` | [Any acute organ failure](zero_shot/prompts/aof.txt). The model answers a separate question. The reference is positive if any component is positive, negative if all four are negative and excluded otherwise. |
| `diagnosis_text`, `icd_codes` | Free-text discharge diagnoses and three-character ICD-10-CM categories. The scorer checks normalized names and code sets. The [clinical matching judge](judges/README.md) evaluates clinical equivalence. |
| `pod_all`, `pod_positive` | Postoperative length of stay, counted in days with surgery on day zero. Both use the [same prompt](zero_shot/prompts/pod.txt). The second runs only on encounters with a reference surgery label of `1`. Unknown intervals are excluded from scoring. |

### Score predictions from your own model

The scorer also accepts a JSONL file with one prediction per case, task, model and setting. Use the PMCID from each input row. For example, a negative sepsis prediction has this format.

```json
{"pmcid":"PMC1234567","model":"my-model","effort":"none","task":"sepsis","valid_output":true,"parsed_prediction":0}
```

Save your rows in `runs/predictions.jsonl` using actual cohort PMCIDs. Set `valid_output` to `false` for unusable responses. The `--strict` flag disables the scorer's attempts to recover malformed predictions.

```bash
python model_statistics/run.py --references cohort.jsonl --forecasts runs/predictions.jsonl --strict --output-dir runs/my-scores
```

## Insight generation

Insight generation is a single-case discovery task. Given only the complete note of one patient, the model lists clinical implications, hypotheses and research questions that the case raises ([prompt](zero_shot/prompts/conclusions.txt)). The [reference insights](conclusion_labeling/prompts/clinical_course.txt) are extracted from the source report, which the model does not receive.

Prepare the requests offline and inspect `runs/insights/inference/discharge_notes.jsonl`.

```bash
python zero_shot/run.py prepare --source cohort.jsonl --tasks conclusions --settings gpt-5.4:none --run-dir runs/insights
```

The two `watch` commands below submit paid OpenAI batches. The first generates insights. Once it finishes, the [judge](judges/README.md) checks each reference insight against the generated list. Scoring the predictions alone reports generation coverage. Include the completed judge run to measure how many reference insights the model recovered.

```bash
python zero_shot/run.py watch --provider openai --run-dir runs/insights
python judges/run.py prepare --protocol conclusions --forecasts runs/insights --references cohort.jsonl --run-dir runs/insight-judge
python judges/run.py watch --run-dir runs/insight-judge
python model_statistics/run.py --references cohort.jsonl --forecasts runs/insights --judges runs/insight-judge --output-dir runs/insight-scores
```

## Build a new cohort

<p align="center">
  <img src="figures/figure2.png" width="100%" alt="Case2EHR drafts a hospitalization from a case report, structures the draft as an EHR-style note, detects and corrects errors, and provides notes for insight generation and outcome prediction.">
</p>
<p><em>Case2EHR and the benchmark. (1) Hospitalization selection and bounded drafting use only events until one hospitalization ends (blue), excluding later outcomes (red). (2) Note structuring converts the draft into a note; the sections known at admission (green) form the admission note. (3) Five error detectors flag sections by majority vote, including those with post-discharge content (temporal leakage), and verified corrections are applied. (4) Generated insights are matched to the authors' insights, and an LLM predicts outcomes from the admission note.</em></p>

[Case2EHR](run_ehr.py) runs in three parts. It [selects case reports](download_and_filtration/README.md), [reconstructs EHR-style notes](ehr_creation/README.md) and [detects and corrects errors](error_pipeline/README.md). Reference labeling follows.

The `parent` preset selects reports first published June 1 through October 23, 2026, and the `extension` preset selects October 24 through November 22. The example below covers November 23 through 30, the last part of the benchmark's collection window, which contributed 26 encounters. To add newer reports, change the two dates. The `run` command accesses PMC and submits paid batches using `OPENAI_API_KEY`. Repeat it with the same arguments to resume. The `verify` command checks saved files and handoffs offline.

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

- **Sepsis** has 74 positives, 4,715 negatives and 42 HPI exclusions. GPT-6.2 Sol (medium) had 53 true positives, 239 false positives and 21 false negatives, for a positive-class F1 of 28.96%.
- **Any acute organ failure** has 210 positives, 4,546 negatives and 75 HPI exclusions. GPT-6.2 Sol (medium) had 169 true positives, 754 false positives and 41 false negatives, for a positive-class F1 of 29.83%.
- **Postoperative length of stay** is known for 923 encounters. The all-case analysis also includes 2,115 encounters without qualifying surgery. The 1,793 unknown intervals are excluded.

Run `python build_submission.py --output ../EdgeCase-EHR.zip` to verify the checksums in `SHA256SUMS` and package the listed software files. The archive excludes study records, run outputs and the two figures. It includes the author names and project links in this README, so it is unsuitable for anonymous review.

</details>

## Citation

```bibtex
@article{littor2026edge,
  title   = {At the Edge of Medical Understanding: Benchmark for Prediction and Insight Generation on Anomalous Cases},
  author  = {Littor, Mika and Naik, Aakanksha and Horvitz, Eric and Hope, Tom},
  journal = {arXiv preprint arXiv:PLACEHOLDER},
  year    = {2026}
}
```
