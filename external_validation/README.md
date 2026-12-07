# External validation on MIMIC-IV v2.2

Appendices F and G.1 use credentialed MIMIC-IV and MIMIC-IV-Note v2.2 data. Run in the environment authorized for those records. Set `MIMIC_HOSP_DIR` to the directory containing uncompressed `admissions.csv` and `diagnoses_icd.csv`, and `MIMIC_DISCHARGE_CSV` to the uncompressed Note discharge CSV. From this directory:

```text
python -m pip install -r requirements.txt
python code/mimic_mortality.py prepare --directory runs/mortality
python code/mimic_diagnoses.py prepare --directory runs/recognition
python code/mimic_icd100.py prepare --directory runs/icd100
```

Preparation selects the published samples locally. The mortality, sepsis and acute heart failure samples each use 250 positive and 250 negative admissions. The ICD study selects ten documented entries per category with unique patients across ten categories. Cohorts and case-level results contain restricted information.

To repeat inference with an authorized API project and credential, set `OPENAI_API_KEY` and use the same directories:

```text
python code/mimic_mortality.py run --directory runs/mortality
python code/mimic_diagnoses.py run --directory runs/recognition
python code/mimic_icd100.py run --directory runs/icd100 --index path/to/index.sqlite
```

The model receives the complete discharge summary for scalar recognition. ICD coding starts with the diagnosis phrase and gets note context only on a low-confidence second pass. The runners reuse cached results on resume. Compare the mortality and recognition summaries with Table F.4 and the ICD category, full-code and index-available results with Table G.1. Model labels `1` and `-1` both count as recognition for sepsis and acute heart failure. Wilson intervals use the corresponding positive or negative reference stratum.
