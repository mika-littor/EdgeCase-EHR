"""Supervised fine-tuning of open models on the benchmark's admission prompts, with out-of-fold
inference and scoring against the zero-shot runs. See README.md for the workflow."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "code"), str(HERE.parent)]

COMMANDS = {
    "folds": "write the outer-fold file (or a fixed holdout) for a cohort",
    "train": "LoRA fine-tuning on one fold (GPU; torchrun or accelerate launch)",
    "infer": "vLLM inference, zero-shot or with an adapter (GPU)",
    "merge": "merge a LoRA adapter into its base model (GPU or CPU)",
    "score": "score forecasts with model_statistics on all notes, a fold or a list",
    "pool": "pool held-out folds and compare with zero-shot (tuned cutoffs, AUPRC, paired bootstrap)",
    "table2": "pool the folds' forecasts into one file, or print the Table 2 values",
    "dx-bootstrap": "paired bootstrap of clinically matched diagnosis micro-F1 between two judge runs",
}


def folds(argv):
    import examples as E
    ap = argparse.ArgumentParser(prog="run.py folds")
    ap.add_argument("--cohort", required=True, help="cohort file or task-labeling dataset folder")
    ap.add_argument("--holdout", default=None,
                    help="roster of held-out PMCIDs: fold 0 = listed notes, fold 1 = the rest")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    records = E.load(args.cohort)
    assignment = E.holdout_folds(records, args.holdout) if args.holdout else E.outer_folds(records)
    E.write_folds(assignment, args.out)
    counts = {k: sum(v == k for v in assignment.values()) for k in sorted(set(assignment.values()))}
    print(f"{len(assignment)} notes; notes per fold: {counts}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        width = max(map(len, COMMANDS))
        lines = "\n".join(f"  {name:{width}s}  {text}" for name, text in COMMANDS.items())
        raise SystemExit(f"usage: run.py COMMAND [options]\n\ncommands:\n{lines}\n\n"
                         "Run `python fine_tuning/run.py COMMAND --help` for the options of a command.")
    command, argv = sys.argv[1], sys.argv[2:]
    if command == "folds":
        return folds(argv)
    module = {"dx-bootstrap": "dx_bootstrap", "table2": "table2"}.get(command, command)
    __import__(module).main(argv)


if __name__ == "__main__":
    main()
