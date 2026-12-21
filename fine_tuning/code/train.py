"""Multi-task LoRA fine-tuning on the eleven admission prompts (S1-S11) for one outer fold.

User turn: the filled prompt; assistant turn: the target string and the end-of-turn token; loss on
the assistant turn only. Training uses the fold's training split minus a 15% validation split
(fixed seed, stratified by surgery); validation loss picks the checkpoint. The held-out fold is
never read here. --shuffle-labels trains the shuffled-label control.
"""
import argparse
import dataclasses
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import chat as C
import examples as E


def main(argv=None):
    ap = argparse.ArgumentParser(prog="run.py train")
    ap.add_argument("--cohort", required=True, help="cohort file or task-labeling dataset folder")
    ap.add_argument("--folds", required=True, help="fold file written by run.py folds")
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True, help="run folder (persistent): adapter, run.json, split.json")
    ap.add_argument("--ckpt-dir", required=True, help="checkpoint folder (scratch)")
    ap.add_argument("--shuffle-labels", action="store_true", help="shuffled-label control")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=64, help="effective batch size")
    ap.add_argument("--micro", type=int, default=8, help="per-device batch size")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=2000, help="validation examples for eval loss")
    ap.add_argument("--eval-micro", type=int, default=None,
                    help="eval batch per GPU (default 2 x --micro); 27B models with FSDP on 48 GB GPUs need 2")
    ap.add_argument("--thinking", action="store_true", help="thinking on, for chat templates that toggle it (off by default)")
    ap.add_argument("--limit-notes", type=int, default=None, help="smoke tests")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke tests")
    ap.add_argument("--fsdp", action="store_true",
                    help="launched by accelerate with FSDP2 (configs/fsdp2*.yaml), for models that do not fit one GPU: "
                         "no load_best_model_at_end; the best adapter is copied from its checkpoint")
    ap.add_argument("--stop-after", type=int, default=None,
                    help="stop at this step with the full-run schedule (throughput probe, DDP/FSDP equivalence)")
    args = ap.parse_args(argv)

    import torch  # noqa: E402
    from peft import LoraConfig, get_peft_model  # noqa: E402
    from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,  # noqa: E402
                              AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed)

    out, ckpt = Path(args.out), Path(args.ckpt_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = E.load(args.cohort)
    train, test = E.split_ids(E.read_folds(args.folds), args.fold)
    fit, val = E.validation_split(recs, train, seed=args.val_seed)
    if args.limit_notes:
        fit, val = fit[:args.limit_notes], val[:max(4, args.limit_notes // 4)]
    labels = E.shuffled_labels(recs, train, seed=1000 + args.seed) if args.shuffle_labels else None
    ex = {"fit": E.examples(recs, fit, labels=labels), "val": E.examples(recs, val, labels=labels)}
    if int(os.environ.get("RANK", "0")) == 0:
        C.write_json(out / "split.json", dict(fold=args.fold, fit=fit, val=val, held_out_n=len(test),
                                         folds_file=str(args.folds)))

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    kw = C.template_kwargs(args.model, args.thinking)
    eos = C.eos_ids(args.model, args.revision, tok)


    def encode(rows):
        enc, dropped = [], 0
        for e in rows:
            p, c = C.completion_ids(tok, e["prompt"], e["target"], kw, eos)
            if len(p) + len(c) > args.max_len:
                dropped += 1
                continue
            enc.append({"input_ids": p + c, "labels": [-100] * len(p) + c, "length": len(p) + len(c),
                        "pid": e["pid"]})
        return enc, dropped


    t0 = time.time()
    data, dropped = {}, {}
    for split in ("fit", "val"):
        data[split], dropped[split] = encode(ex[split])
    assert not any(dropped.values()), f"examples over --max-len: {dropped}"
    eval_rows = random.Random(0).sample(data["val"], min(args.eval_n, len(data["val"])))
    tokens_per_epoch = sum(r["length"] for r in data["fit"])
    print(json.dumps({"fit_examples": len(data["fit"]), "val_examples": len(data["val"]),
                      "tokens_per_epoch": tokens_per_epoch, "encode_s": round(time.time() - t0)}), flush=True)


    class Rows(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            return self.rows[i]


    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            m = len(b["input_ids"])
            ids[i, :m] = torch.tensor(b["input_ids"])
            lab[i, :m] = torch.tensor(b["labels"])
            att[i, :m] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


    multimodal = hasattr(AutoConfig.from_pretrained(args.model, revision=args.revision), "vision_config")
    if multimodal:
        # Image-text-to-text checkpoint (Qwen3.5, Gemma 4): load the full model class, freeze the vision
        # encoder, and put LoRA on the language model's linear layers only.
        model = AutoModelForImageTextToText.from_pretrained(args.model, revision=args.revision,
                                                            dtype=torch.bfloat16, attn_implementation="sdpa")
        leaves = sorted({n.rsplit(".", 1)[-1] for n, m in model.named_modules()
                         if isinstance(m, torch.nn.Linear) and ".language_model." in n})
        targets = r"^model\.language_model\..*\.(" + "|".join(leaves) + r")$"
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa")
        leaves, targets = None, "all-linear"
    for n, p in model.named_parameters():
        p.requires_grad_(False)  # base model frozen, vision encoder included; LoRA adds the trainable weights
    model.config.use_cache = False
    set_seed(args.seed)  # same LoRA initialisation on every rank and in DDP and FSDP runs
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    lora_modules = sorted({n.split(".lora_A")[0] for n, _ in model.named_parameters() if ".lora_A." in n})
    assert lora_modules and not any(("visual" in n or "vision" in n) for n in lora_modules), lora_modules[:5]
    model.print_trainable_parameters()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    accum = max(1, args.batch // (args.micro * world))
    steps_per_epoch = math.ceil(math.ceil(len(data["fit"]) / (args.micro * world)) / accum)
    total = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    wanted = dict(output_dir=str(ckpt), per_device_train_batch_size=args.micro,
                  per_device_eval_batch_size=args.eval_micro or args.micro * 2, gradient_accumulation_steps=accum,
                  learning_rate=args.lr, num_train_epochs=args.epochs, max_steps=args.max_steps,
                  lr_scheduler_type="cosine", warmup_steps=max(1, math.ceil(args.warmup * total)), bf16=True,
                  logging_steps=10, eval_strategy="steps", eval_steps=min(args.eval_every, total),
                  save_strategy="steps", save_steps=min(args.eval_every, total), save_total_limit=2,
                  load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
                  report_to="none", seed=args.seed, data_seed=args.seed, remove_unused_columns=False,
                  dataloader_num_workers=2, group_by_length=True, length_column_name="length",
                  gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.fsdp:
        # With FSDP2 and PEFT, load_best_model_at_end is unreliable: keep every checkpoint and copy the
        # best adapter at the end.
        assert os.environ.get("ACCELERATE_USE_FSDP", "").lower() == "true", "--fsdp needs accelerate launch with configs/fsdp2*.yaml"
        wanted.update(load_best_model_at_end=False, save_total_limit=None)
    known = {f.name for f in dataclasses.fields(TrainingArguments)}
    unsupported = sorted(set(wanted) - known)
    targs = TrainingArguments(**{k: v for k, v in wanted.items() if k in known})


    class StopAfter(TrainerCallback):
        def on_step_end(self, a, state, control, **kw):
            if state.global_step >= args.stop_after:
                control.should_training_stop = control.should_evaluate = control.should_save = True
            return control


    trainer = Trainer(model=model, args=targs, train_dataset=Rows(data["fit"]),
                      eval_dataset=Rows(eval_rows), data_collator=collate,
                      callbacks=[StopAfter()] if args.stop_after else None)
    t1 = time.time()
    result = trainer.train()
    train_s = time.time() - t1
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"rank {os.environ.get('RANK', '0')} peak GPU memory {peak:.1f} GiB", flush=True)
    peaks = [peak]
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        peaks = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(peaks, peak)
        torch.distributed.barrier()
    if not trainer.is_world_process_zero():
        raise SystemExit(0)
    best = trainer.state.best_model_checkpoint
    adapter = out / "adapter"
    if adapter.exists():
        shutil.rmtree(adapter)
    if args.fsdp:
        assert best and Path(best).is_dir(), f"no best checkpoint: {best}"
        adapter.mkdir()
        for fn in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(Path(best) / fn, adapter / fn)
    else:
        trainer.model.save_pretrained(adapter)  # best checkpoint (load_best_model_at_end)
    C.write_json(out / "run.json", dict(
        args=vars(args), code_git=C.git_hash(E.ROOT), versions=C.versions(),
        gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        unsupported_training_args=unsupported, world_size=world, effective_batch=args.micro * world * accum,
        chat_template_kwargs=kw, completion_paths=dict(C.PATHS), model_class=type(model.base_model.model).__name__,
        model_registry=C.registry(args.model, args.revision), lora_target_leaves=leaves, lora_modules=len(lora_modules),
        fit_notes=len(fit), val_notes=len(val),
        fit_examples=len(data["fit"]), val_examples=len(data["val"]), eval_examples=len(eval_rows),
        examples_by_pid={p: sum(r["pid"] == p for r in data["fit"]) for p in E.PIDS},
        dropped_unparseable_targets=sorted(set(E.DROPPED_UNPARSEABLE)), fsdp=args.fsdp, stop_after=args.stop_after,
        peak_gpu_memory_gib=[round(p, 1) for p in peaks],
        tokens_per_epoch=tokens_per_epoch, steps=trainer.state.global_step, best_checkpoint=best,
        best_eval_loss=trainer.state.best_metric, train_seconds=round(train_s),
        train_tokens_per_s=round(result.metrics.get("train_samples_per_second", 0) * tokens_per_epoch / len(data["fit"]), 1),
        train_metrics=result.metrics, log_history=trainer.state.log_history))
    print(json.dumps({"best_eval_loss": trainer.state.best_metric, "steps": trainer.state.global_step,
                      "train_s": round(train_s)}))
