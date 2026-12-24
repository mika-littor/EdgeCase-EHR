# Zero-shot outcome prediction and insight generation

[run.py](run.py) prepares requests, runs models and collects results. The two benchmark tasks use different parts of the same reconstructed note. In the commands and saved files, `forecasts` refers to model outputs and `conclusions` selects insight generation.

## Admission-time outcome prediction

The 12 admission tasks use 11 prompts. The two postoperative length of stay tasks share a prompt and have separate request IDs.

| Outcome | Prompts |
| --- | --- |
| In-hospital mortality, operating-room surgery and sepsis | [Mortality](prompts/mortality.txt), [Surgery](prompts/major_surgery.txt), [Sepsis](prompts/sepsis.txt) |
| Acute heart failure, acute lung injury, acute kidney injury and acute liver failure | [AHF](prompts/ahf.txt), [ALI](prompts/ali.txt), [AKI](prompts/aki.txt), [ALF](prompts/alf.txt) |
| Any acute organ failure | [Any AOF](prompts/aof.txt) |
| Discharge diagnoses and ICD-10-CM categories | [Diagnosis names](prompts/diagnosis_text.txt), [ICD categories](prompts/icd_codes.txt) |
| Postoperative length of stay, measured in days from surgery to discharge | [Shared prompt](prompts/pod.txt) |

For Any AOF, the model answers a separate binary question (`--tasks aof`). The reference combines the four organ failure labels. For postoperative length of stay, the answer is `None` or a nonnegative day, with surgery on day zero. The `pod_positive` task uses the saved surgery label only to select eligible encounters.

## Inputs

From this directory, pass `--source ../cohort.jsonl` after the [Quick start](../README.md#quick-start). The runner also accepts a completed [task labeling dataset](../task_labeling/README.md) directory or a standalone JSONL or CSV file. Corrected records supply `pmcid` and `ehr` (or `generated_ehr_after_correction`). The sender projects Allergies, Chief Complaint, History of Present Illness (HPI), Past Medical History, Social History, Family History, Physical Exam, and Medications on Admission. Preparation records missing or duplicated headings. Projection is based on section boundaries. Later events written inside a retained section can remain in the input.

Previously frozen admission notes can instead supply `pmcid` and `admission_note` with the eight headings. For `pod_positive`, supply `operating_room_surgery` in the case records or pass a separate JSONL or CSV with `--routing`. Label text and the full discharge note stay out of the admission-time prediction request.

## Prepare and send

Run these commands from this directory with Python 3.12. The cloud sender uses the standard library.

```text
python run.py list-settings
python run.py prepare --source ../cohort.jsonl --settings gpt-6.2-sol:medium claude-sonnet-5:off --run-dir runs/parent
```

`prepare` writes requests locally and reports their count. By default it selects all 12 admission tasks. Use `--tasks` to choose specific outcomes. [settings.json](configs/settings.json) records the 21 model settings, checkpoint revisions, reasoning and decoding controls, and token caps.

### Matching the paper's model coverage

`--settings all` pairs every selected task with all 21 settings. The paper evaluated the four individual organ failures (`ahf`, `ali`, `aki`, `alf`) on 17 settings. For those analyses, omit GPT-6.2 Sol (high), GPT-6.2 Astra (low and high) and GPT-6.3 Astra (high). The pooled Any AOF outcome was evaluated on all 21.

To prepare the eight admission tasks evaluated with GPT-6.3 Astra (high), run the following command.

```text
python run.py prepare --source ../cohort.jsonl --settings gpt-6.3-astra:high --tasks mortality major_surgery sepsis aof diagnosis_text icd_codes pod_all pod_positive --run-dir runs/astra-high
```

### Run the prepared requests

The commands below use the two-provider example in `runs/parent`. For the Astra example, run `python run.py watch --provider openai --run-dir runs/astra-high`. Cloud submission can incur charges.

Set `OPENAI_API_KEY` for OpenAI or `ANTHROPIC_API_KEY` for Anthropic. Submit and collect separately, use `once` for a single submission and collection pass, or use `watch` to continue until the selected cloud batches reach a terminal state.

```text
python run.py submit --provider openai --run-dir runs/parent
python run.py collect --provider openai --run-dir runs/parent
python run.py watch --provider anthropic --run-dir runs/parent
```

The [cloud sender](pipeline/cloud.py) uses OpenAI Responses Batch and Anthropic Message Batches. It persists upload, submission, and collection receipts for resume. Ambiguous Anthropic submissions require the accepted provider receipt before the sender can resume that shard. [Claude Message Batches API](https://platform.claude.com/docs/en/api/http/messages/batches/create)

For Gemma 4, MedGemma, or Qwen, choose a recorded local setting during preparation and use `local`. The [local runner](pipeline/gpu.py) uses CUDA, PyTorch, Transformers with Gemma 4 support, and Accelerate. It loads the recorded revision in BF16 and applies the checkpoint's native chat template. In both thinking modes, Gemma 4 draws one sample per request at temperature 1.0 and top-p 0.95. The runner resets the PyTorch CPU and CUDA seeds to 54 before generation. MedGemma and Qwen use greedy decoding.

```text
python run.py prepare --source ../cohort.jsonl --settings google/gemma-4-31B-it:off --run-dir runs/local-gemma
python run.py local --run-dir runs/local-gemma
```

`results/forecasts.jsonl` contains the available terminal outcomes and strict parses. Raw responses, refusals, invalid formats, and truncated responses remain recorded. `results/manifest.json` reports coverage and hashes. The [sepsis prediction prompt](prompts/sepsis.txt) asks about sepsis or septic shock during this hospitalization. See the [reference labels and eligibility rules](../README.md#sepsis-prediction).

The [model identifier file](configs/model_identifiers.json) lists each requested model and reasoning setting with the returned identifier or local checkpoint when available. For GPT-6.3 Astra (high), the paper specifies the request identifier. A `null` returned identifier means the response metadata has not been verified.

## Insight generation

Use `--tasks conclusions` to generate clinical insights. The [insight prompt](prompts/conclusions.txt) takes the complete corrected note as its only clinical input. The [reference insights](../conclusion_labeling/README.md) come from full case reports.

```text
python run.py prepare --source ../cohort.jsonl --tasks conclusions --settings gpt-6.2-sol:medium --run-dir runs/conclusions
python run.py watch --provider openai --run-dir runs/conclusions
```

Cloud models and Gemma with thinking enabled use an 8,192-token output cap for insight generation. Other local settings use 2,048 tokens. The runner saves the complete notes in `inference/discharge_notes.jsonl` and writes the generated insights as `statements` in `results/forecasts.jsonl`. A standalone `None` becomes an empty list. The parser accepts more than ten insights when the model supplies them.

When a run includes both outcome prediction and insight generation, the runner prepares the appropriate input for each task.

## Evaluation

Use the [model judges](../judges/README.md) to compare predicted diagnoses and generated insights with their references. The [statistics runner](../model_statistics/README.md) exports coverage and metrics by task and model setting.
