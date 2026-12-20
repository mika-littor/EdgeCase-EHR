"""Paired bootstrap for clinically matched diagnosis micro-F1 between two judged runs (for
example fine-tuned and zero-shot), resampling notes. Each run keeps its own scored notes, as in
model_statistics (unscored notes add nothing), so the point estimates equal the judge's metrics."""
import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    d = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            d[r["pmcid"]] = (r["tp"], r["fp"], r["fn"]) if r["status"] == "scored" else (0, 0, 0)
    return d


def micro_f1(t):
    return 2 * t[..., 0] / (2 * t[..., 0] + t[..., 1] + t[..., 2])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="run.py dx-bootstrap")
    ap.add_argument("--first", required=True, help="results/forecasts_judged.jsonl of the first judge run")
    ap.add_argument("--second", required=True, help="results/forecasts_judged.jsonl of the second judge run")
    ap.add_argument("--notes", type=int, default=None, help="expected number of notes (checked)")
    ap.add_argument("--draws", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    a, b = load(args.first), load(args.second)
    ids = sorted(set(a) | set(b))
    if args.notes is not None and len(ids) != args.notes:
        raise ValueError(f"expected {args.notes} notes, found {len(ids)}")
    A = np.array([a.get(i, (0, 0, 0)) for i in ids], float)
    B = np.array([b.get(i, (0, 0, 0)) for i in ids], float)
    pa, pb = micro_f1(A.sum(0)), micro_f1(B.sum(0))
    rng = np.random.default_rng(args.seed)
    n = len(ids)
    out_a, out_b = [], []
    for start in range(0, args.draws, 2000):
        k = min(2000, args.draws - start)
        W = rng.multinomial(n, np.full(n, 1 / n), size=k).astype(float)
        out_a.append(micro_f1(W @ A))
        out_b.append(micro_f1(W @ B))
    da, db = np.concatenate(out_a), np.concatenate(out_b)
    q = lambda x: (np.percentile(x, [2.5, 97.5]) * 100).tolist()
    res = {"first": args.first, "second": args.second, "draws": args.draws, "seed": args.seed, "notes": n,
           "first_micro_f1": pa * 100, "first_ci": q(da),
           "second_micro_f1": pb * 100, "second_ci": q(db),
           "diff": (pa - pb) * 100, "diff_ci": q(da - db),
           "p_two_sided": float(min(1, 2 * min((da - db <= 0).mean(), (da - db >= 0).mean())))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
