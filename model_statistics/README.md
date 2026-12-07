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

Add `--admission-notes first/inference/admission_notes.jsonl final/inference/admission_notes.jsonl` to check the eight headings and run the temporal expression screen. The files together must cover the reference roster exactly once. The runner writes matched rule names by section to `temporal_screen.json` and binary rows with `population=unflagged`. Table K.1 uses GPT-6.2 Sol (medium).
