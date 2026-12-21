"""Response mechanics per setting and task, and where two settings disagree on binary outcomes.

Checks that errors are not artifacts of the pipeline: finish reasons, unusable answers, answers at
the output-token cap, output and reasoning tokens, diagnosis list lengths, and for one pair of
settings the eligible notes on which only one of them was wrong. No API calls."""

import argparse
import collections
import json
import statistics
from pathlib import Path

import loaders as L
from loaders import BINARY, HEADLINE

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="run.py mechanics", description=__doc__)
    ap.add_argument("--cohort", required=True, help="cohort file or task-labeling dataset folder")
    ap.add_argument("--forecasts", action="append", required=True, metavar="NAME=PATH[#MODEL:EFFORT]",
                    help="a forecast export or run folder (repeatable)")
    ap.add_argument("--pair", metavar="A,B", help="two forecast sets to compare on the binary outcomes")
    ap.add_argument("--settings", type=Path, default=ROOT / "zero_shot" / "configs" / "settings.json",
                    help="settings file with the output-token cap per task")
    ap.add_argument("--out", type=Path, help="also write the report here")
    args = ap.parse_args(argv)
    caps = json.loads(args.settings.read_text(encoding="utf-8"))["caps"]
    records = L.cohort(args.cohort)
    labels = {r["pmcid"]: r["labels"] for r in records}
    F = dict(L.forecasts(x) for x in args.forecasts)
    lines = ["== Mechanics per setting and task: rows, finish reasons, unusable, at cap (98% of the cap), "
             "median and max output tokens, median reasoning tokens"]
    tasks = sorted({k[0] for f in F.values() for k in f})
    for t in tasks:
        for name, f in F.items():
            rows = [r for k, r in f.items() if k[0] == t]
            if not rows:
                continue
            finish = collections.Counter(r.get("finish_reason") for r in rows)
            unusable = sum(not L.usable(r) for r in rows)

            def usage(r):
                return r.get("usage") or {}

            out = [usage(r).get("output_tokens", r.get("output_tokens") or 0) for r in rows]
            reasoning = [(usage(r).get("output_tokens_details") or {}).get("reasoning_tokens", 0) for r in rows]
            cap = caps.get(t, 0)
            at_cap = sum(o >= 0.98 * cap for o in out) if cap else "?"
            lines.append(f"{t:15s} {name:16s} n {len(rows)} {dict(finish)} unusable {unusable} at_cap {at_cap} "
                         f"out median {statistics.median(out):.0f} max {max(out)} "
                         f"reasoning median {statistics.median(reasoning):.0f}")
    if args.pair:
        a, _, b = args.pair.partition(",")
        lines.append(f"\n== Binary outcomes: eligible notes on which {a} and {b} disagree")
        for t in HEADLINE + [t for t in BINARY if t not in HEADLINE]:
            lab = BINARY[t]
            c = collections.Counter()
            for p in sorted(labels):
                y = labels[p][lab]
                va, vb = L.binary(F[a].get((t, p))), L.binary(F[b].get((t, p)))
                if y not in (0, 1) or va is None or vb is None or va == vb:
                    continue
                if y == 0:
                    c[f"{a}_only_FP" if va == 1 else f"{b}_only_FP"] += 1
                else:
                    c[f"{a}_only_FN" if va == 0 else f"{b}_only_FN"] += 1
            if c:
                lines.append(f"{t:14s} {dict(sorted(c.items()))}")
    lines.append("\n== Diagnosis lists")
    for name, f in F.items():
        n = [len(v) for k, r in f.items() if k[0] == "diagnosis_text"
             for v in [L.parsed(r) if L.usable(r) else None] if isinstance(v, list)]
        if n:
            lines.append(f"{name}: predicted diagnoses per note mean {statistics.mean(n):.2f} "
                         f"median {statistics.median(n)}")
    lines.append("reference diagnoses per note mean "
                 f"{statistics.mean(len(v['textual_discharge_diagnoses']) for v in labels.values()):.2f}")
    text = "\n".join(lines)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "mechanics.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
