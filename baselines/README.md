# Admission-only comparisons

Run from the repository root in a separate Python 3.12 environment. The example uses the archived cohort CSV with corrected notes, the five explicit-HPI labels and the later sepsis-only export. Omit the overrides if the cohort already has all revised labels. Keep all inputs and outputs in an authorized data environment.

```text
python -m pip install -r baselines/requirements.txt
python baselines/run.py --cohort cohort.csv --hpi-labels hpi.csv --sepsis-labels r4.csv --output runs/baselines/full.json
python baselines/run.py --cohort cohort.csv --sepsis-labels r4.csv --tasks sepsis --forecasts runs/s3 --compare gpt-6.2-sol medium --output runs/baselines/sepsis.json
```

The first command after installation fits all eight binary tasks plus discharge timing and ICD categories. The second selects sepsis and adds a paired comparison with the named setting. Forecasts use the same saved-output recovery rules as [model statistics](../model_statistics/README.md). All scores are proportions. The difference is baseline minus comparator on their shared usable, eligible admissions. Binary intervals and paired F1 intervals use 50,000 admission resamples with seed 20261205. They condition on the fitted forecasts. The generator restarts for each interval, so endpoints can vary slightly from analyses using one stream across tasks.

## Training and evaluation

The commands accept a cohort in the documented benchmark schema regardless of its size. Binary tasks need at least three eligible training examples per class in every outer split. POD and ICD evaluation also need their corresponding label columns. Use `--folds` and `--fold-seed` to change the outer splits, or `--holdout` to supply a separate test roster. The commands below describe the published defaults.

1. Sort by PMCID. Use five shuffled folds with seed 42, keeping every task for an encounter in the same fold. Only the eight projected admission sections enter the vectorizer. Fit word unigram and bigram TF–IDF on the outer training notes, with minimum document frequency two and sublinear term frequency.
2. Remove excluded labels from supervised fitting and scoring for each task. Choose the balanced logistic classifier's cutoff by pooled out-of-fold F1 inside three stratified training folds. Refit the vectorizer within each inner fold. Break ties at the highest threshold. The JSON includes the outer vocabularies' sizes, thresholds and fold assignments.
3. Fit ridge regression on known postoperative days. Round to the nearest nonnegative integer. Compare with training-fold median and mode. Report both the known-surgery arm and a full arm gated by the surgery classifier. A predicted absence of surgery misses an eligible known day. A reference day of −1 is unknown.
4. Fit ridge models for three-character ICD categories. Predict the training median number of categories, three in each benchmark fold. Compare with training-fold frequency and break frequency ties alphabetically. Report counts by training frequency, including categories unseen at training time. Whole-cohort frequency and day seven are descriptive checks.

Add `--exclude runs/scores/temporal_screen.json` to remove flagged notes from both fit and test **after** assigning folds. Add `--holdout november.txt` for the later collection in place of cross-validation. The roster contains the 222 later cases, one PMCID per line. The revised sepsis holdout has only two positives among 221 eligible cases. The full, refitted unflagged and holdout F1 values are 20.07%, 18.57% and 20.00%. Full-cohort paired F1 against GPT-6.2 Sol medium differs by −8.89 percentage points (95% interval −15.33 to −2.39).

## Diagnosis evidence in admission text

`python baselines/code/span_icd.py cohort.csv catalog.json MODEL_DIR runs/spans.json` compares lexical retrieval with SapBERT. Supply a JSON mapping from category to English description and the local tokenizer.json and model_quantized.onnx from revision `84f14c64141bd096a5101e444ab8f20ddc88fe0d`. The catalog and weights remain external.

Admission copy measures how many discharge categories can be recovered from diagnoses explicitly written at admission. It uses a cohort CSV, the recorded GPT-5.4 snapshot and a compatible local terminology index. Add --paper-replay to check the published counts, prompt hashes and index digest. The following three commands submit **paid API requests** with `OPENAI_API_KEY`. Use only authorized inputs. The last command summarizes existing runs offline.

```text
python baselines/code/admission_copy.py cohort.csv index.sqlite runs/copy
python baselines/code/admission_copy.py cohort.csv index.sqlite runs/copy/chief_complaint_hpi --scope chief_complaint_hpi
python baselines/code/admission_copy.py cohort.csv index.sqlite runs/copy/past_medical_history --scope past_medical_history
python baselines/run.py --cohort cohort.csv --copy-runs runs/copy --output runs/overlap.json
```

The joint run recovered 5,808 of 16,202 category assignments (35.85%). The separate runs share 2,034 matches. The past-medical-history run alone adds 1,359 matches over the chief complaint and HPI run.

## Optional CodiEsp coding check

Use the CodiEsp test archive and scoring files linked in the asset terms. Add --paper-replay to the GPT coding command to validate the published test size and index digest. These retrospective coding checks use a separate corpus. The second command sends authorized Spanish test texts to the API and incurs charges. Supply the official directory containing testD.tsv, testX.tsv and codiesp-D_codes.tsv. Use a new output directory for each run.

```text
python baselines/code/codiesp.py corpus.zip catalog.json MODEL_DIR runs/english.json
python baselines/code/codiesp_pipeline.py corpus.zip index.sqlite task_labeling/prompts/icd_1.txt task_labeling/prompts/icd_2.txt runs/coding
python baselines/code/codiesp_score.py OFFICIAL_DIR runs/coding MODEL_DIR runs/english.json runs/codiesp --shared
```
