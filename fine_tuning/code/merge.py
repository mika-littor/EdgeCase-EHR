"""Merge a LoRA adapter into its base model, for serving with vLLM when it cannot load the
adapter itself."""
import argparse
import shutil
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="run.py merge")
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    src = Path(snapshot_download(args.model, revision=args.revision))
    config = AutoConfig.from_pretrained(args.model, revision=args.revision)
    cls = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    base = cls.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(args.out, safe_serialization=True)
    out = Path(args.out)
    for f in src.iterdir():  # tokenizer, chat template, processor configs
        if not f.name.endswith((".safetensors", ".index.json")) and not (out / f.name).exists():
            shutil.copy(f, out / f.name)
    print("merged into", out)
