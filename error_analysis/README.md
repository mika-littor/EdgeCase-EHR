# Error analysis

These tools examine errors in outcome prediction and distinguish model mistakes from issues with the pipeline, reference labels or diagnosis judge. They read predictions from the zero-shot or fine-tuning stage, diagnosis-judge runs from the [judges](../judges/README.md), and the cohort used for scoring.

| Command | What it does | Cost |
| --- | --- | --- |
| `outcomes` | Error statistics per outcome for several sets of predictions, with paired overlaps | Offline |
| `typing` | A model classifies diagnosis and ICD-10-CM errors in two sets of predictions for the same notes | `send` is paid |
| `blinded` | Samples errors that only one of two settings made, hides which setting made them, and counts the reviewers' labels | Offline; the review is done by people or a model |
| `mechanics` | Finish reasons, answers at the token cap, unusable answers, and where two settings disagree | Offline |

## Setup

Run `python -m pip install -r error_analysis/requirements.txt` from the repository root. No GPU is needed. The tools use the fine-tuning stage's cohort loader and admission-note projection, which are the same as the zero-shot stage's.

## Inputs

- `--cohort`: any cohort format the [fine-tuning stage](../fine_tuning/README.md#inputs) accepts, such as a completed task-labeling dataset folder or a CSV with `pmcid`, `ehr` and the reference fields.
- `--forecasts NAME=PATH`: a prediction file (`forecasts.jsonl`) or a run folder that holds `results/forecasts.jsonl`. NAME labels the set in the report. A zero-shot export can hold several settings. Pick one with `NAME=PATH#MODEL:EFFORT`, for example `#gpt-6.2-sol:high`.
- `--judge NAME=PATH` or `--first-judge PATH`: a diagnosis-judge run folder, or its `results/forecasts_judged.jsonl`. The same `#MODEL:EFFORT` suffix applies.

## Outcome statistics

`outcomes` writes `report.md` and `results.json` with:
- for each binary outcome, decoded answers with precision, recall and F1, and AUROC and AUPRC where the model outputs include P(yes);
- error overlaps within each `--pair`, and how many sets of predictions detect each positive;
- surgery F1 by subgroup and note-length tercile, and rare-outcome recall by note length;
- postoperative-day errors in the full arm;
- ICD-10-CM list lengths, runaway lists, and recall by reference position and by chapter;
- clinically matched diagnosis recall, split by whether the admission note already names the diagnosis.

This compares the fine-tuned and zero-shot Qwen3.5-27B predictions. Add more `--forecasts`, `--pair` and `--judge` options for more models. Each `--subset` is a PMCID list, one per line, such as the temporal-screen splits.

```text
python error_analysis/run.py outcomes --cohort cohort.csv --forecasts "FT 27B=runs/ft/pooled/sft_all_27b/forecasts.jsonl" --forecasts "ZS 27B=runs/ft/zs_qwen3.5-27b_off/forecasts.jsonl" --pair "FT 27B,ZS 27B" --judge "FT 27B=runs/ft/judge/diagnosis_27b" --judge "ZS 27B=runs/ft/judge/diagnosis_zs27b" --subset flagged=flagged.txt --subset unflagged=unflagged.txt --out runs/errors/outcomes
```

## LLM error typing

`typing prepare` samples notes on which both sets have judged diagnosis lists and at least one diagnosis error. Each sampled note gets one request per set. The first `--icd-notes` sampled notes also get one ICD-10-CM request per set with false-positive categories. The model sees the admission note, the full discharge summary, both lists and the judge's matches. It types:
- each missed reference diagnosis by availability at admission, role in the stay, and any near-miss prediction;
- each unmatched prediction as a near miss, true but unlisted, a symptom, not confirmed, contradicted or a duplicate;
- each false-positive ICD-10-CM category in a similar way.

The instructions are in [prompts](prompts/). At most `--cap` errors per list are sent. The report weights them back to the full count.

```text
python error_analysis/run.py typing prepare --cohort cohort.csv --first "FT=runs/ft/pooled/sft_all_27b/forecasts.jsonl" --first-judge runs/ft/judge/diagnosis_27b --second "ZS=runs/ft/zs_qwen3.5-27b_off/forecasts.jsonl" --second-judge runs/ft/judge/diagnosis_zs27b --run-dir runs/errors/typing_27b
python error_analysis/run.py typing send --run-dir runs/errors/typing_27b --limit 6 --max-usd 1
python error_analysis/run.py typing send --run-dir runs/errors/typing_27b --max-usd 9
python error_analysis/run.py typing report --run-dir runs/errors/typing_27b
```

`send` needs `OPENAI_API_KEY`. It sends requests one at a time and saves each answer under `responses/`, so a rerun skips saved answers. The first `send` above is a six-request pilot. Sending stops once the estimated cost of all saved answers passes `--max-usd`. The estimate uses `--price-in` and `--price-out`, in USD per million tokens; set them to the provider's current prices. The report gives each error type per 100 notes and as a share of each set's errors, with paired bootstrap intervals over notes.

## Blinded review

`blinded sample` collects, per outcome, the eligible notes on which only one of the two settings was wrong. It samples false positives and misses from each side, plus reference diagnoses that only one setting's list missed. It then shuffles the items into chunks of 30. A chunk holds the discharge note and the error, but not the setting. `key.jsonl` records which setting made each error, and `pools.json` holds the full counts.

```text
python error_analysis/run.py blinded sample --cohort cohort.csv --first "astra=runs/gpt-6.2/results/forecasts.jsonl#gpt-6.2-astra:high" --second "sol=runs/gpt-6.2/results/forecasts.jsonl#gpt-6.2-sol:high" --first-judge runs/judge-astra-high --second-judge runs/judge-sol-high --out runs/errors/blinded
```

Reviewers follow [blinded_review.txt](prompts/blinded_review.txt). It gives the reference-label rules and the categories:
- real error, label error, defensible or unclear for binary false positives;
- real miss or label error for binary misses;
- real miss, near miss, judge error or reference issue for diagnoses.

Each reviewer writes one JSON line per item. `blinded report` merges the labels with the key and counts the categories per outcome and setting.

```text
python error_analysis/run.py blinded report --out runs/errors/blinded --labels runs/errors/blinded/labels
```

## Mechanics

`mechanics` reports, for each setting and task, the finish reasons, unusable answers, answers within 2% of the output-token cap in [settings.json](../zero_shot/configs/settings.json), and output and reasoning tokens. With `--pair`, it also counts the eligible notes on which only one setting was wrong. It also reports the length of each setting's diagnosis lists.

```text
python error_analysis/run.py mechanics --cohort cohort.csv --forecasts "sol high=runs/gpt-6.2/results/forecasts.jsonl#gpt-6.2-sol:high" --forecasts "astra high=runs/gpt-6.2/results/forecasts.jsonl#gpt-6.2-astra:high" --pair "astra high,sol high" --out runs/errors/mechanics
```

## Benchmark cross-check

With the study's predictions, judge runs and saved answers, these commands reproduce the saved analyses exactly:
- `outcomes` for the fine-tuned and zero-shot Qwen3.5-9B, Qwen3.5-27B and MedGemma 27B predictions.
- `typing` for Qwen3.5-27B fine-tuned against zero-shot, with GPT-6.2 Sol (low) as the typing model:
  - the same 455 requests for 150 sampled notes; the first 100 of these notes also get ICD-10-CM requests;
  - the same report;
  - in the sample, the fine-tuned model matches 45.2% of 434 reference diagnoses, against 44.2% zero-shot.
- `blinded` for GPT-6.2 Astra (high) against GPT-6.2 Sol (high):
  - the same 243 items, chunks and key;
  - for example, 40 of the 40 sampled sepsis false positives that only Astra (high) made are labeled real errors.
- `mechanics` for the three December GPT-6.2 settings:
  - no binary answer reached its token cap;
  - Astra (high) made 210 sepsis false positives that Sol (high) did not, against 15 the other way.
