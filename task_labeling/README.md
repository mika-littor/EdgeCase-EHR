# Task reference labeling from corrected discharge notes

This project labels the retained EHRs produced by the [error pipeline](../error_pipeline/README.md). It uses corrected discharge summaries to construct study references. Each run freezes the selected tasks, exact note text and SHA-256, prompts, model settings, and the local index identity for ICD coding.

## Task definitions

| Task | Input and output |
| --- | --- |
| `mortality` | Full corrected note. `1` for documented death during the indexed hospitalization and `0` otherwise. Death after discharge is outside the indexed encounter. [Prompt](prompts/mortality.txt) |
| `surgery` | History of Present Illness and Brief Hospital Course. `1` for a completed operation of a type ordinarily performed in an operating room during the index admission and `0` otherwise. [Parent prompt](prompts/surgery_parent.txt) · [Extension prompt](prompts/surgery.txt) |
| `pod` | Full corrected note for surgery-positive cases. Surgery is day 0. A supported operation-to-discharge interval is a nonnegative integer. `-1` means unknown timing. Surgery-negative cases skip the model and export JSON `null` or CSV `None`. The full-cohort and surgery-positive evaluations share these references. [Prompt](prompts/pod.txt) |
| `sepsis` | Full corrected note. `-1` for an established current-hospitalization diagnosis explicitly documented in the HPI, `1` for an explicitly confirmed diagnosis in the current encounter when the HPI criterion is unmet, regardless of onset time, and `0` otherwise. [Prompt](prompts/sepsis.txt) |
| `organ` | Full corrected note. Four independent calls use the [AHF](prompts/ahf.txt), [ALI](prompts/ali.txt), [AKI](prompts/aki.txt), and [ALF](prompts/alf.txt) labeling prompts. `-1` marks a confirmed current-encounter diagnosis documented in the HPI, `1` marks a confirmed current-encounter diagnosis without that HPI criterion, and `0` marks the remaining cases. Pooled AOF is `1` if any component is `1`, `0` if all are `0`, and `-1` otherwise. |
| `text` | Deterministically extract individual entries from Discharge Diagnosis. The [recorded parser](pipeline/sections.py) handles numbered entries or unnumbered lines, removes placeholders, and preserves clinical wording and qualifiers. |
| `icd` | Map each of the same extracted diagnosis entries to one or two independently codable components. Save the code-description evidence and export full codes plus unique three-character categories per admission. [First-pass prompt](prompts/icd_1.txt) · [Context-pass prompt](prompts/icd_2.txt) |

[Scalar routing](pipeline/scalars.py) and [response parsing](pipeline/scalar_parsers.py) enforce the task contracts. The scalar tasks use `gpt-5.4-2026-03-05` with reasoning disabled and 512 completion tokens. Conditional POD uses `gpt-6.2-sol` with medium reasoning, an 8,192-token cap, and the Responses endpoint. Both use Batch. The parent preset retains the executed June surgery prompt ending. The extension preset follows the November labeling waves.

## ICD mapping and evidence

[The ICD runner](pipeline/icd.py) obtains at most ten candidates per query from the local SQLite index. The first pass sees the diagnosis text alone. A low overall confidence sends the diagnosis, first selection, prior queries, and complete corrected note into the contextual pass. The wrapper blocks repeated queries, including word reordering, and requires every selected code-description pair to appear among that phase's tool results. It validates the split, collapses duplicate component codes, and takes the minimum confidence across the split and components. Each phase allows 20 turns and up to two recoveries for invalid or failed turns. Raw requests, responses, query results, and phase transitions remain in the run artifacts.

The main cohort export retains completed ICD selections at every confidence level, as in the final cohort format. The per-diagnosis export records the final confidence, and `icd_10_cm_codes_medium_or_high` provides the higher-confidence subset. Unfinished diagnosis items remain unresolved.

Supply a local terminology index built from the SNOMED CT description snapshot, SNOMED CT-to-ICD-10-CM human-readable map TSV, and ICD-10-CM 2026 code-description file. [build_index.py](build_index.py) builds the SQLite schema used by the runner. See the [asset notes](../TERMS.md) for official sources.

```text
python build_index.py build --database index.sqlite --descriptions path/to/snomed-descriptions.txt --map path/to/snomed-icd-map.tsv --icd-codes path/to/icd10cm-codes-2026.txt
```

## Run locally

Run from this directory with Python 3.12. The project uses the standard library and SQLite FTS5. For all tasks, point to the completed error-pipeline dataset and the saved ICD index.

```text
python run.py prepare --source ../runs/ehr-parent/04_standardized --preset parent --icd-db index.sqlite --run-dir runs/parent
```

Use `--preset extension` with the corresponding error-pipeline output and a separate run directory. A standalone JSONL input can supply `pmcid` and `generated_ehr_after_correction` or the archived corrected-note field `ehr`. To run a single task, select it explicitly. POD automatically adds its surgery prerequisite, and ICD also exports the underlying text diagnosis entries.

```text
python run.py prepare --source ../runs/ehr-parent/04_standardized --tasks text --run-dir runs/text-only
python run.py prepare --source ../runs/ehr-parent/04_standardized --tasks pod --run-dir runs/pod
```

`prepare` freezes inputs and writes requests locally. It finishes textual-only runs without credentials. For model-backed tasks, set `OPENAI_API_KEY` and optionally `OPENAI_POD_API_KEY` for a separate POD account. `once` does one Batch pass and `watch` resumes until completion or a case needs attention.

```text
python run.py once --run-dir runs/parent
python run.py watch --run-dir runs/parent
```

Use `dataset/task_labels.jsonl` or `dataset/cohort_labels.csv` for released results. `case_statuses.jsonl` records task-level progress and inapplicable POD labels. `label_provenance.jsonl`, `icd_diagnosis_results.jsonl`, `batches/`, and `icd_states/` preserve the evidence for each note. `dataset_manifest.json` records completion and hashes.

The sepsis and four organ prompts are the final explicit-HPI versions used to relabel all 4,831 encounters. The other assets come from the June operating-room surgery and GPT-6.2 Sol POD runs, together with the mortality and ICD prompts used in the June and November production waves. New runs create stable PMCID-based identifiers and regenerate automated labels. The historical released references and human pilot adjudications remain separate study artifacts.
