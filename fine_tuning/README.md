# Supervised fine-tuning

This stage fine-tunes open models on the benchmark's admission-time outcome prediction prompts and compares them with their own zero-shot runs on the same notes. For each of five outer folds it trains one multi-task LoRA adapter on all eleven admission targets (S1–S11), predicts the held-out fold with vLLM, and scores the pooled out-of-fold predictions with the [statistics runner](../model_statistics/README.md). Prompts, admission notes and output parsing come from the [zero-shot stage](../zero_shot/README.md), so fine-tuned and zero-shot models see the same inputs byte for byte.

| Command | What it does | Hardware |
| --- | --- | --- |
| `folds` | Writes the outer-fold file, or a fixed holdout | CPU |
| `train` | LoRA fine-tuning on one fold, with checkpoint selection by validation loss | GPU |
| `infer` | Zero-shot or adapter inference, optionally with P(1) at the first answer token | GPU |
| `merge` | Merges an adapter into its base model when vLLM cannot serve the adapter | GPU or CPU |
| `score` | Scores predictions on all notes, one fold, a validation split or a listed subset | CPU |
| `pool` | Pools the held-out folds and compares with zero-shot: decoded and tuned F1, AUPRC, AUROC, paired bootstrap | CPU |
| `table2` | Pools the folds' predictions into one file, or prints the Table 2 values | CPU |
| `dx-bootstrap` | Paired bootstrap of clinically matched diagnosis micro-F1 between two judge runs | CPU |

Run every command from the repository root as `python fine_tuning/run.py COMMAND`. Add `--help` to a command for all of its options.

## Setup

Use Python 3.12 or later and a separate environment. Training and inference need CUDA GPUs. Scoring needs only NumPy and scikit-learn.

```text
python -m pip install -r fine_tuning/requirements.txt
```

For Qwen3.5 training, also install `flash-linear-attention==0.6.1` and `causal-conv1d==1.7.0`. Without them, Transformers uses a much slower path for the Gated DeltaNet layers. The runs used Python 3.13 and the pinned versions above on NVIDIA L40S GPUs (48 GB).

## Inputs

`--cohort` takes the same inputs as the [baselines](../baselines/README.md): a completed [task labeling](../task_labeling/README.md) dataset folder, or CSV or JSONL with `pmcid`, the corrected note in `ehr`, and the reference fields. A JSON list of `{pmcid, ehr, labels}` records also works. Every command sorts notes by PMCID.

Each note yields up to eleven training examples. The user turn is the filled zero-shot prompt and the assistant turn is the target followed by the end-of-turn token. The loss covers the assistant turn only.

| Prompt | Target |
| --- | --- |
| S1–S8 (mortality, surgery, sepsis, four organs, any AOF) | `0` or `1`. A note with reference −1 is left out of that target. |
| S9 (postoperative day) | The day, or `None` without surgery. An unknown day (−1) is left out. |
| S10 (ICD-10-CM categories) | Comma-separated categories, or `None` |
| S11 (discharge diagnoses) | One diagnosis per line, or `None` |

A target that the strict zero-shot parser cannot read back is left out. In the benchmark this applies to one diagnosis list, whose item "2:1 atrial flutter" parses as a list marker. `train` records such drops in `run.json`.

## Workflow

The example uses Qwen3.5-9B on the five benchmark folds. Paths under `runs/ft/` are only suggestions. Put checkpoints on scratch storage: a 27B checkpoint takes about 2 GB.

### 1. Folds

```text
python fine_tuning/run.py folds --cohort cohort.csv --out runs/ft/folds.csv
```

The folds are the baselines' outer folds: five shuffled folds with seed 42 over PMCID-sorted notes. On the benchmark each fold holds 966 or 967 notes. Training holds out a further 15% of each training split for validation, stratified by surgery with seed 0.

### 2. Zero-shot comparator

The comparator is the same base model, prompts and decoding without an adapter. `--p1` adds P(1) for the binary prompts. `pool` needs it for the tuned cutoffs and AUPRC.

```text
python fine_tuning/run.py infer --cohort cohort.csv --model Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --name qwen3.5-9b --effort off --decoding greedy --cap-profile Qwen/Qwen2.5-72B-Instruct:greedy --p1 --out runs/ft/zs_qwen3.5-9b_off
python fine_tuning/run.py score --cohort cohort.csv --forecasts runs/ft/zs_qwen3.5-9b_off/forecasts.jsonl --out runs/ft/zs_qwen3.5-9b_off/score_all
```

`--cap-profile` takes the token caps of a [zero-shot setting](../zero_shot/configs/settings.json). Qwen3.5 runs with thinking off and the paper's Qwen caps. Add `--thinking` and sampling options for a thinking-on run. Use `--tp` for tensor parallelism.

### 3. Train one fold

Qwen3.5-9B trains with data parallelism on two GPUs:

```text
torchrun --standalone --nproc_per_node 2 fine_tuning/run.py train --cohort cohort.csv --folds runs/ft/folds.csv --fold 0 --model Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --lr 2e-4 --micro 4 --out runs/ft/sft_qwen3.5-9b_f0 --ckpt-dir scratch/sft_qwen3.5-9b_f0
```

The 27B models shard the base model with FSDP2 on four GPUs. Use `configs/fsdp2_gemma3.yaml` for MedGemma.

```text
accelerate launch --config_file fine_tuning/configs/fsdp2.yaml --num_processes 4 fine_tuning/run.py train --cohort cohort.csv --folds runs/ft/folds.csv --fold 0 --model Qwen/Qwen3.5-27B --revision fc05daec18b0a78c049392ed2e771dde82bdf654 --lr 1e-4 --micro 4 --fsdp --eval-micro 2 --out runs/ft/sft_qwen3.5-27b_f0 --ckpt-dir scratch/sft_qwen3.5-27b_f0
```

The defaults are the settings of the runs. LoRA has rank 16, alpha 32 and dropout 0.05 on every linear layer of the language model. The vision encoder of a multimodal checkpoint stays frozen. Training runs for two epochs with an effective batch of 64 examples, a cosine schedule with 3% warmup, bf16 and a maximum length of 2,048 tokens. Every benchmark example fits that length, and training stops if one does not. Validation loss on 2,000 validation examples is checked every 100 steps, and the best checkpoint becomes `adapter/`. Each fold took 1,088 steps.

| Model | Revision | Learning rate | Parallelism | Time per fold on L40S GPUs |
| --- | --- | --- | --- | --- |
| Qwen/Qwen3.5-9B | `c202236` | 2e-4 | DDP, 2 GPUs | about 3 hours |
| Qwen/Qwen3.5-27B | `fc05dae` | 1e-4 | FSDP2, 4 GPUs | 9–10 hours |
| google/medgemma-27b-text-it | `5b667cf` | 1e-4 | FSDP2, 4 GPUs | 10–13 hours |

[configs/models.json](configs/models.json) records the full revisions. `train` refuses a different revision of a registered model. `--shuffle-labels` trains the shuffled-label control, in which each training note takes the whole label record of another training note.

### 4. Predict and score the fold

Predict the validation split, which `pool` uses to choose cutoffs, and the held-out fold. Then score the held-out fold.

```text
python fine_tuning/run.py infer --cohort cohort.csv --folds runs/ft/folds.csv --notes val:0 --model Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --adapter runs/ft/sft_qwen3.5-9b_f0/adapter --name qwen3.5-9b-sft-f0 --effort off --decoding greedy --cap-profile Qwen/Qwen2.5-72B-Instruct:greedy --p1 --out runs/ft/sft_qwen3.5-9b_f0/val
python fine_tuning/run.py infer --cohort cohort.csv --folds runs/ft/folds.csv --notes test:0 --model Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --adapter runs/ft/sft_qwen3.5-9b_f0/adapter --name qwen3.5-9b-sft-f0 --effort off --decoding greedy --cap-profile Qwen/Qwen2.5-72B-Instruct:greedy --p1 --out runs/ft/sft_qwen3.5-9b_f0/test
python fine_tuning/run.py score --cohort cohort.csv --folds runs/ft/folds.csv --notes test:0 --forecasts runs/ft/sft_qwen3.5-9b_f0/test/forecasts.jsonl --out runs/ft/sft_qwen3.5-9b_f0/test_score
```

On one L40S, the 9B held-out fold takes about 26 minutes, including the P(1) pass. MedGemma uses `--decoding greedy --cap-profile google/medgemma-27b-text-it:greedy` for both its zero-shot and fine-tuned runs. If vLLM cannot load an adapter, merge it and pass the merged folder with `--revision none`:

```text
python fine_tuning/run.py merge --model Qwen/Qwen3.5-27B --revision fc05daec18b0a78c049392ed2e771dde82bdf654 --adapter runs/ft/sft_qwen3.5-27b_f0/adapter --out scratch/merged_27b_f0
```

Repeat steps 3 and 4 for folds 1–4.

### 5. Pool the folds and compare with zero-shot

```text
python fine_tuning/run.py pool --cohort cohort.csv --folds runs/ft/folds.csv --runs "runs/ft/sft_qwen3.5-9b_f{k}" --zero-shot runs/ft/zs_qwen3.5-9b_off/forecasts.jsonl --name qwen3.5-9b --label Qwen3.5-9B --draws 50000 --out runs/ft/pooled/qwen3.5-9b.json --export runs/ft/pooled/export_9b
```

`pool` reports four views of each binary outcome over the pooled held-out notes:

- decoded F1 reads the answer as model_statistics does;
- tuned F1 thresholds P(1) at the cutoff chosen on each fold's validation notes, using the TF-IDF baseline's rule (the highest cutoff that reaches the maximum F1);
- AUPRC and AUROC use P(1).

The zero-shot comparator gets its own cutoffs from the same validation notes. Acute liver failure and acute lung injury have too few validation positives for a cutoff and report decoded F1 only. Differences come with a paired bootstrap over notes (seed 20261205). `--also NAME=FILE` adds another prediction file, such as a thinking-on run, with decoded F1 only. `pool` also checks that its decoded counts equal model_statistics on each fold.

`--export` writes the pooled held-out predictions in the zero-shot row format. There are four files: `sft`, `sft-tuned` (cutoff decisions), `zs` and `zs-tuned`. The TF-IDF baseline compares with them directly:

```text
python baselines/run.py --cohort cohort.csv --forecasts runs/ft/pooled/export_9b/sft-tuned.jsonl --compare qwen3.5-9b-sft-tuned off --output runs/ft/tfidf/compare_qwen3.5-9b-sft-tuned.json
```

### 6. Table 2 values

Pool the held-out predictions of all folds into one file, and score it on all notes for POD, ICD-10-CM categories and exact diagnosis names. Then print the table next to the zero-shot run scored in step 2.

```text
python fine_tuning/run.py table2 concat --folds runs/ft/folds.csv --runs "runs/ft/sft_qwen3.5-9b_f{k}" --name qwen3.5-9b-sft --out runs/ft/pooled/sft_all_9b/forecasts.jsonl
python fine_tuning/run.py score --cohort cohort.csv --forecasts runs/ft/pooled/sft_all_9b/forecasts.jsonl --out runs/ft/pooled/score_all_9b
python fine_tuning/run.py table2 report --title Qwen3.5-9B --fine-tuned runs/ft/pooled/score_all_9b/per_model.json --zero-shot runs/ft/zs_qwen3.5-9b_off/score_all/per_model.json --zero-shot-title "Zero-shot (thinking off)" --pool runs/ft/pooled/qwen3.5-9b.json
```

When the zero-shot comparator lacks ICD category and diagnosis predictions, `--zero-shot-lists` takes the ICD-10-CM and diagnosis scores from another scored run of the same model.

### 7. Clinical matching of diagnoses

Judge the pooled file with the two-stage [diagnosis judge](../judges/README.md), which reads only the `diagnosis_text` rows. Then compare two judged runs with a paired bootstrap over notes. `watch` submits paid OpenAI batches and needs `OPENAI_API_KEY`.

```text
cd judges
python run.py prepare --protocol diagnosis --forecasts ../runs/ft/pooled/sft_all_9b/forecasts.jsonl --references ../cohort.csv --run-dir ../runs/ft/judge/diagnosis_9b
python run.py watch --run-dir ../runs/ft/judge/diagnosis_9b
python run.py evaluate --run-dir ../runs/ft/judge/diagnosis_9b
cd ..
python fine_tuning/run.py dx-bootstrap --first runs/ft/judge/diagnosis_9b/results/forecasts_judged.jsonl --second runs/ft/judge/diagnosis_zs9b/results/forecasts_judged.jsonl --notes 4831 --out runs/ft/judge/dx_boot_9b_vs_zs9b.json
```

## Subsets and the November holdout

`pool --keep LIST` scores and exports only the listed held-out notes, one PMCID per line, such as the unflagged notes of the temporal screen. Cutoffs still come from each fold's full validation notes.

For the November holdout, write a two-fold file in which fold 0 holds the 222 later notes. Then train and predict fold 0 as in steps 3 and 4.

```text
python fine_tuning/run.py folds --cohort cohort.csv --holdout november.txt --out runs/ft/folds_november.csv
python fine_tuning/run.py pool --cohort cohort.csv --folds runs/ft/folds_november.csv --fold-ids 0 --runs runs/ft/sft_qwen3.5-9b_nov --zero-shot runs/ft/zs_qwen3.5-9b_off/forecasts.jsonl --name qwen3.5-9b --draws 50000 --out runs/ft/holdout/qwen3.5-9b_nov.json --export runs/ft/holdout/export_9b
python baselines/run.py --cohort cohort.csv --holdout november.txt --forecasts runs/ft/holdout/export_9b/sft-tuned.jsonl --compare qwen3.5-9b-sft-tuned off --output runs/ft/holdout/tfidf_compare_qwen3.5-9b-sft-tuned.json
```

## Benchmark cross-check

Pooled out-of-fold values on the 4,831 notes, as percentages. The binary columns are tuned F1. POD is exact accuracy on the 923 known days of the full-arm prompt. The zero-shot comparators are thinking-off Qwen3.5 runs and a greedy MedGemma rerun. MedGemma's zero-shot ICD-10-CM and diagnosis values come from the paper's MedGemma run.

| Model | Surgery | Mortality | Sepsis | Any AOF | POD | ICD-10-CM micro-F1 | Dx micro-F1, clinical matching |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-9B fine-tuned | 85.66 | 25.00 | 27.35 | 38.78 | 9.97 | 27.37 | 38.73 |
| Qwen3.5-9B zero-shot | 80.27 | 22.85 | 35.20 | 25.00 | 2.71 | 1.22 | 32.97 |
| Qwen3.5-27B fine-tuned | 86.94 | 27.54 | 34.29 | 45.78 | 10.08 | 36.61 | 41.18 |
| Qwen3.5-27B zero-shot | 82.79 | 23.67 | 32.21 | 32.88 | 9.32 | 14.31 | 35.26 |
| MedGemma 27B fine-tuned | 85.54 | 23.21 | 36.51 | 37.39 | 7.26 | 25.50 | 38.49 |
| MedGemma 27B zero-shot | 79.91 | 19.93 | 32.17 | 25.35 | 9.64 | 1.18 | – |

The eligible notes are 4,831 for surgery and mortality, 4,789 for sepsis and 4,756 for any AOF, with 2,716, 160, 74 and 210 positives. Diagnosis matching covers 14,963 reference diagnoses.
