# Zero-shot forecasting and EHR hypotheses

[run.py](run.py) prepares and sends the zero-shot requests used for the ACL cohort. The exact executed templates are in the [separate prompts folder](prompts/).

## Admission forecasting

| Arms | Prompts |
| --- | --- |
| In-hospital mortality, operating-room surgery, sepsis | [Mortality](prompts/mortality.txt), [Surgery](prompts/major_surgery.txt), [Sepsis](prompts/sepsis.txt) |
| Acute heart failure, acute lung injury, acute kidney injury, acute liver failure | [AHF](prompts/ahf.txt), [ALI](prompts/ali.txt), [AKI](prompts/aki.txt), [ALF](prompts/alf.txt) |
| Discharge diagnoses and ICD-10-CM categories | [Diagnosis names](prompts/diagnosis_text.txt), [ICD categories](prompts/icd_codes.txt) |
| All-case POD and reference-surgery-positive POD | [Shared POD prompt (as executed)](prompts/pod.txt) |

The surgery and POD prompts retain their original numbered headings from the executed versions.

The pooled acute organ failure reference combines the four component labels. Each model forecasts that endpoint with a separate binary prompt (`--tasks aof`). POD outputs are `None` or a nonnegative day. Both POD arms use the same prompt and separate request IDs. The surgery-positive arm uses the saved reference surgery label for routing only.

## Inputs

Pass the completed [task labeling dataset](../task_labeling/README.md) directory or a standalone JSONL or CSV file. Corrected records supply `pmcid` and `ehr` (or `generated_ehr_after_correction`). The sender projects Allergies, Chief Complaint, History of Present Illness (HPI), Past Medical History, Social History, Family History, Physical Exam, and Medications on Admission. Preparation records missing or duplicated headings. Projection is based on section boundaries. Later events written inside a retained section can remain in the input.

Previously frozen admission notes can instead supply `pmcid` and `admission_note` with the eight headings. For the surgery-positive POD arm, supply `operating_room_surgery` in the case records or pass a separate JSONL or CSV with `--routing`. Label text and the full discharge note stay out of the forecast request.

## Prepare and send

Run these commands from this directory with Python 3.12. The cloud sender uses the standard library.

```text
python run.py list-settings
python run.py prepare --source ../task_labeling/runs/parent/dataset --settings gpt-6.2-sol:medium claude-sonnet-5:off --run-dir runs/parent
```

`prepare` writes requests locally and reports their count. Select arms with `--tasks`, or use all 12 admission arms by default. `--settings all` prepares all 20 recorded settings. [settings.json](configs/settings.json) records checkpoint revisions, reasoning and decoding controls, and token caps.

Set `OPENAI_API_KEY` and/or `ANTHROPIC_API_KEY` for the selected provider. Submit and collect separately, use `once` for a single submission and collection pass, or use `watch` to continue until the selected cloud batches reach a terminal state.

```text
python run.py submit --provider openai --run-dir runs/parent
python run.py collect --provider openai --run-dir runs/parent
python run.py watch --provider anthropic --run-dir runs/parent
```

The [cloud sender](pipeline/cloud.py) uses OpenAI Responses Batch and Anthropic Message Batches. It persists upload, submission, and collection receipts for resume. Ambiguous Anthropic submissions require the accepted provider receipt before the sender can resume that shard. [Claude Message Batches API](https://platform.claude.com/docs/en/api/http/messages/batches/create)

For Gemma 4, MedGemma, or Qwen, choose a recorded local setting during preparation and use `local`. The [local runner](pipeline/gpu.py) uses CUDA, PyTorch, Transformers with Gemma 4 support, and Accelerate. It loads the recorded revision in BF16 and applies the checkpoint's native chat template. In both thinking modes, Gemma 4 draws one sample per request at temperature 1.0 and top-p 0.95. The runner resets the PyTorch CPU and CUDA seeds to 54 before generation. MedGemma and Qwen use greedy decoding.

```text
python run.py prepare --source ../task_labeling/runs/parent/dataset --settings google/gemma-4-31B-it:off --run-dir runs/local-gemma
python run.py local --run-dir runs/local-gemma
```

`results/forecasts.jsonl` contains the available terminal outcomes and strict parses. Raw responses, refusals, invalid formats, and truncated responses remain recorded. `results/manifest.json` reports coverage and hashes. The [sepsis forecast](prompts/sepsis.txt) asks about sepsis or septic shock during this hospitalization. See the [reference labels and eligibility rules](../README.md#sepsis-prediction). The [model identifiers](configs/model_identifiers.json) separate requested names from the returned snapshots and local revisions for all 20 settings. The local runner uses the recorded checkpoint settings on the available CUDA devices.

## Discharge-note conclusions and hypotheses

Select `--tasks conclusions` for discharge-note hypotheses. It fills the exact [zero-shot prompt](prompts/conclusions.txt) with the full corrected discharge summary as its only clinical input. The separate [clinical-course report extraction](../conclusion_labeling/README.md) supplies the full-report references for judging.

```text
python run.py prepare --source ../task_labeling/runs/parent/dataset --tasks conclusions --settings gpt-6.2-sol:medium --run-dir runs/conclusions
python run.py once --provider openai --run-dir runs/conclusions
```

Use `--settings all` for the 20 recorded settings, then send the cloud batches with `submit` or `watch` and run the local settings with `local`. The conclusions arm uses an 8,192-token cap for cloud models and Gemma with thinking enabled. Other local settings use 2,048 tokens. This arm freezes `inference/discharge_notes.jsonl` and exports validated lines as `statements` in `results/forecasts.jsonl`. A standalone `None` becomes an empty list. The parser allows more than ten statements, following the prompt.

The prompt and request format come from the completed full-cohort conclusions run. The default task list selects the 12 admission arms in Table E.2, which share eleven prompts. When both kinds of tasks are requested, each uses its own frozen note view.

The pooled acute organ failure arm is available as `--tasks aof`. It uses its own [binary prompt](prompts/aof.txt) with the admission note and a 2,048-token cap. It can run in a separate directory or in an explicit list of admission tasks.

Use the [model judge runner](../judges/README.md) to evaluate completed free-text diagnosis and conclusion forecasts against their reference lists.

Use the [per-model statistics runner](../model_statistics/README.md) to score the saved outputs and export coverage and metrics by task and model setting.
