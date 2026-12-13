# Per-model benchmark statistics

[run.py](run.py) evaluates each model and reasoning setting on the supplied cohort. It writes `per_model.csv` for tables and `per_model.json` for programmatic use. Each row names the task, scoring method, and eligible population. The JSON also records input hashes and whether format recovery was enabled.

```text
python run.py --references ../task_labeling/runs/parent/dataset --forecasts ../zero_shot/runs/parent ../zero_shot/runs/conclusions --judges ../judges/runs/diagnosis --output-dir runs/paper
```

- `--references` takes a completed [task labeling bundle](../task_labeling/README.md) or a standalone reference CSV or JSONL. Use the benchmark snapshot whose PMCIDs define the denominator. Conclusion-only coverage needs only case IDs. A judged conclusion run supplies the report reference lists through its own result export.
- `--forecasts` takes one or more [zero-shot run directories](../zero_shot/README.md) or standalone JSONL or gzipped JSONL. A standalone row needs `pmcid`, `model`, `effort`, `task`, `valid_output`, and, when valid, `parsed_prediction`. The `conclusions` task also accepts `statements` for its list. The separately collected pooled AOF arm uses `task: "aof"`.
- `--judges` takes one or more [judge run directories](../judges/README.md) after they have published results. It can also be used independently of `--forecasts`. Use additional judge directories to include the supplementary diagnosis protocols or conclusion pair scores.
- The default applies the archived presentation-recovery rules to identified responses with sufficient response metadata. Use `--strict` to score the saved strict parses. For published values, use the paper’s frozen forecast and judge snapshots, including accepted retries. The runner rejects duplicate case records within a task, model, and effort.

| Endpoint | Statistics and denominator |
| --- | --- |
| Mortality, OR surgery, sepsis, and organ failure | Confusion counts, positive-class F1, precision, recall, specificity, and accuracy on usable forecasts. The eligible set excludes `-1` for sepsis and organ failure. Pooled AOF uses the separate binary forecast and the four component references. |
| ICD and exact diagnosis names | Item-level micro-precision, recall, and F1 plus whole-set exact accuracy. ICD codes are reduced to three-character categories. Exact diagnosis names normalize Unicode, case, whitespace, and surrounding periods. |
| Postoperative day | Exact accuracy divides by eligible cases. One- and two-day tolerances also divide by all eligible cases. A correct no-surgery forecast earns credit at both tolerances. MAE, median absolute error and RMSE use numeric pairs. Reports the full arm including `None`, its known-day subset, and the separate surgery-positive arm. Each arm excludes unknown reference days. The surgery-decision output treats a numeric POD forecast as surgery-positive. |
| Clinically judged lists | Pools the per-forecast TP, FP, and FN from each judge protocol and reports judged coverage, whole-set accuracy, and shortlist counts where available. Two-stage matching uses the judge pipeline’s score-4 threshold. |
| Conclusions and hypotheses | Reports usable, invalid, missing, and empty lists and statement counts. The benchmark judge reports recovered references, micro-recall and any-match rate on all scored cases and on the intersection of usable forecasts across the supplied settings. Empty lists recover zero references. Pairwise matching is a separate pilot analysis. |

The coverage fields distinguish missing records, invalid outputs, and unresolved judgments. Empty lists and an explicit POD `None` count as usable. Undefined ratios appear as empty cells in CSV and `null` in JSON. The runner works offline.


## Replaying the November 30 analysis

For an archived cohort that predates the explicit-HPI relabeling, add `--hpi-labels revised/cohort_labels.csv`. The file must contain exactly one row per cohort PMCID, with sepsis, AHF, ALI, AKI and ALF columns (the full output column names are also accepted). New label exports can be scored directly.

Add `--bootstrap` to attach percentile interval columns to the highest observed score in each supplied Table 2 endpoint and population, including ties. Each interval uses 50,000 admission-level resamples, seed 20261205, and a fixed winning setting. All diagnoses from a sampled admission stay together. The original and revised binary analyses use separate seeded streams in table order. Other endpoints restart the generator for each interval. Percentile endpoints can differ slightly from the manuscript’s archived draws. Use all settings and the completed judgments to select the published winners.

Add `--admission-notes first/inference/admission_notes.jsonl final/inference/admission_notes.jsonl` to check the eight headings and run the temporal expression screen. The files together must cover the reference roster exactly once. The runner writes matched rule names by section to `temporal_screen.json` and binary rows for both `flagged` and `unflagged` populations. Table K.1 uses GPT-6.2 Sol (medium).

## Revised sepsis and admission cues

From the repository root, replay the revised sepsis run with the following command. Its two-column references file contains `pmcid,sepsis`. Use a fresh output directory.

```text
python model_statistics/run.py --references r4.csv --sepsis-forecasts runs/s3 --admission-notes runs/s3/inference/admission_notes.jsonl --bootstrap --output-dir runs/scores
```

For a combined analysis, supply the original cohort under `--references` and other forecasts under `--forecasts`. Apply the five-column update with `--hpi-labels` if necessary, then the two-column update with `--sepsis-labels r4.csv`. The latter affects sepsis only. Each label update must cover every PMCID once. The optional `--sepsis-forecasts` replaces the **entire** older sepsis arm, so pass all the S3 settings you intend to score. A prepared run still requires completed forecasts before scoring.

The temporal screen flagged 440 of 4,831 notes. Its expressions can match a prior hospitalization. A flag identifies a candidate for review. The separate physician review remains in progress. On the revised sepsis arm, 4,356 unflagged and 433 flagged notes are eligible. Bootstrap intervals use the full eligible population. A supervised refit after exclusions uses [baselines/run.py](../baselines/run.py).

Add `--mentions` with `--admission-notes` to write `mentions.json`. Use `--confirmed-operations reviewed.csv` for the paper's broader surgery-cue split. This external CSV has one `pmcid` per reviewed surgery-positive note. The analysis combines the 209 reviewed operations with planned or completed operation wording in the chief complaint or HPI. The combined screen identified 860 notes and left 3,971 without a cue. Each stratum includes its own always-positive F1. Omitting this CSV gives the automated screen alone.

For clinical diagnosis recall, supply a complete `diagnosis` judge directory and label rows with ordered `textual_discharge_diagnoses`. The analysis uses the judge's saved one-to-one matches. It counts both normalized literal names and shortened head phrases. The latter matched 2,857 of 14,963 reference assignments in 1,895 notes. The rank correlation compares full recall with recall on unnamed diagnoses among settings with complete judgments. Install SciPy from [the baseline requirements](../baselines/requirements.txt) for this correlation.

## Insight list length and order

Use the full per-reference conclusions judge directory or its `forecasts_judged.jsonl` file. These examples run from the repository root.

```text
python model_statistics/code/insights.py --full runs/full-judge --output-dir runs/lists --random-five
python judges/run.py prepare --protocol conclusions --forecasts runs/lists/first5.jsonl --references findings.jsonl --run-dir runs/k5
python judges/run.py prepare --protocol conclusions --forecasts runs/lists/first10.jsonl --references findings.jsonl --run-dir runs/k10
```

The first command samples 500 cases from the sorted intersection of usable settings with seed 20261208. For another cohort, set --sample-size to a value within the available intersection and optionally pass --sample-seed. The archived intersection contains 4,818 cases and the sample contains 4,910 references. Empty lists score zero. Unchanged lists and identical lists for the same case reuse the original decisions. Each generated JSONL requests judgments only for uncached lists. Skip empty files. Keep these outputs private.

After completing the two [judge runs](../judges/README.md), supply the corresponding directories. Only the judge submission steps require model access.

```text
python model_statistics/code/insights.py --full runs/full-judge --first5 runs/k5 --first10 runs/k10 --bootstrap --random-five --output-dir runs/lists
```

`recall.json` gives pooled reference recall, mean encounter recall and separate counts below, at and up to five statements. Bootstrap mode uses 50,000 paired encounter resamples for full common-cohort and first-five comparisons, with pointwise and simultaneous 95% intervals in percentage points. Simultaneous intervals use the maximum absolute standardized deviation across setting pairs within a metric and condition.

The optional random-five check uses the ten settings selected for the follow-up in the script. Choose other settings with --random-five-settings, using the model__effort names in recall.json. It samples without replacement using seed 20261212 plus case and setting, preserving original relative order. The archived rerun was pending. The tool reports missing judgments as pending and accepts a completed run via `--random5`.

For the repeatability audit, run `python model_statistics/code/repeatability.py decisions.jsonl` on saved model decisions. Supply 200 unique requests per stratum (`full`, `first_5`, `first_10`), each with `request_sha256`, `stratum`, `saved` and `repeat`. The two scores are binary integers. Use --per-stratum for another balanced sample. The audit used seed 20261210. Agreement was 585/600 (97.5%) with equal weighting of the three strata.

## Independent review exports

`python model_statistics/code/agreement.py judge reference.csv review.csv` compares a blinded export with saved labels. Both files need `cohort_id,pmcid,case_number,gold_index`. The reference adds `judge_score,reference_score,student_adjudicated` and the review adds `doctor_score`. Recorded adjudications are counted separately. The first 50 distinct reports in the judge audit contributed 81 statements.

For `extraction`, use its separate 50-report sample with 314 statements and 50 omission decisions. In place of the judge index and scores, both files use `row_type` (case or statement), `statement_number` (one-based), `statement_index` (zero-based), `statement_present` and `missing_idea`. On the reference side, encode full source support as 1 and partial or unsupported as 0. Keep unanswered review cells blank and retain every row. The tool reports paired coverage, agreement and Cohen's kappa for each decision type. No reviewer files are distributed.
