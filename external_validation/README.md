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

## Optional local Gemma check

The original GPT recognition run keeps the [earlier sepsis prompt](prompts/sepsis.txt) by default. The separate Gemma 4 31B experiment uses the [revised R.4 prompt](../task_labeling/prompts/sepsis.txt). The experiments have different sampling schemes. Keep these checks separate from admission forecasting.

Use a Linux environment authorized for the data, with the two paths above and procedures_icd.csv available under the hospital directory. Supply the local checkpoint snapshot directory named `842da3794eaa0b77d5f08bae87a17459d91ff475`, a compatible GPU runtime with vLLM and Transformers supporting Gemma 4 tool calls and reasoning, and the original terminology index. The three samples each contain 500 admissions and can overlap. The following commands run from this directory. Choose a new protected directory for preparation.

```text
python code/gemma/prepare.py --directory runs/gemma
python code/gemma/infer.py --directory runs/gemma --model SNAPSHOT --index INDEX --shard 0 --shards 1 --gpus 2
python code/gemma/score.py --directory runs/gemma
```

For parallel inference, run each zero-based shard once with a fixed shard count. Resume with identical inputs, model, prompts and shard count. Confirm `complete` in summary.json and inspect missing and invalid counts. The coding adapter uses native Gemma tool calls, a local two-pass loop and schema instructions. The GPT API runner and the Gemma implementation differ. Procedure dates and billing codes serve as proxies. Preserve the distinction between numeric POD coverage and accuracy among numeric predictions. All intermediate records, model outputs and databases belong in the authorized environment.
