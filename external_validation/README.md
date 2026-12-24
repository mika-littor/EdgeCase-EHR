# External validation on MIMIC-IV v2.2

Appendices F and G.1 use credentialed MIMIC-IV and MIMIC-IV-Note v2.2 data. Run in the environment authorized for those records. Set `MIMIC_HOSP_DIR` to the directory containing uncompressed `admissions.csv` and `diagnoses_icd.csv`, and `MIMIC_DISCHARGE_CSV` to the uncompressed Note discharge CSV. From this directory:

```text
python -m pip install -r requirements.txt
python code/mimic_mortality.py prepare --directory runs/mortality
python code/mimic_diagnoses.py prepare --directory runs/recognition
python code/mimic_icd100.py prepare --directory runs/icd100
```

Preparation selects the published samples locally. The mortality, sepsis and acute heart failure samples each use 250 positive and 250 negative admissions. The ICD study selects ten documented entries per category with unique patients across ten categories. Cohorts and case-level results contain restricted information.

Scoring requires a completed local cache with the cohort files, `run_manifest.json` and `results.sqlite`. Diagnosis recognition uses the [benchmark sepsis labeling prompt](../task_labeling/prompts/sepsis.txt). The scorer rejects a cache when its prompt or cohort hashes differ. The ICD script also needs the index used for the run.

```text
python code/mimic_mortality.py score --directory runs/mortality
python code/mimic_diagnoses.py score --directory runs/recognition
python code/mimic_icd100.py score --directory runs/icd100 --index path/to/index.sqlite
```

The score command reads archived decisions and writes aggregate results. The run subcommand is retained as an alias. For new inference, use the local runner below in an environment authorized for the data. Follow [PhysioNet's guidance on MIMIC data and online services](https://www.physionet.org/news/post/llm-responsible-use/).

Discharge-note recognition counts both 1 and −1 as documented sepsis or acute heart failure. Its Wilson intervals use the corresponding positive or negative reference stratum. The ICD report includes category agreement, full-code agreement and separate results for targets present in the index.

## Optional local Gemma check

The local Gemma check uses the same [sepsis labeling prompt](../task_labeling/prompts/sepsis.txt). Its sampling scheme differs from the cached recognition study. Both evaluate documentation in discharge notes.

Use a Linux environment authorized for the data, with the two paths above and procedures_icd.csv available under the hospital directory. For replay, add --paper-replay and use the local checkpoint snapshot directory named `842da3794eaa0b77d5f08bae87a17459d91ff475`, a compatible GPU runtime with vLLM and Transformers supporting Gemma 4 tool calls and reasoning, and the original terminology index. The three samples default to 500 admissions each and can overlap. Set --sample-size and --seed for an alternate sample. The following commands run from this directory. Choose a new protected directory for preparation.

```text
python code/gemma/prepare.py --directory runs/gemma
python code/gemma/infer.py --directory runs/gemma --model SNAPSHOT --index INDEX --shard 0 --shards 1 --gpus 2
python code/gemma/score.py --directory runs/gemma
```

For parallel inference, run each zero-based shard once with a fixed shard count. The run records the cohort, prompts, index, checkpoint metadata and shard settings and checks them on resume. Confirm `complete` in summary.json and inspect missing and invalid counts. The coding adapter uses native Gemma tool calls, a local two-pass loop and schema instructions. The GPT API runner and the Gemma implementation differ. Procedure dates and billing codes serve as proxies. Preserve the distinction between numeric POD coverage and accuracy among numeric predictions. All intermediate records, model outputs and databases belong in the authorized environment.
