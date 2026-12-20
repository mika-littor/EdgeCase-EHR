"""Score forecasts with model_statistics/run.py on a set of notes: all, a held-out fold, a fold's
validation split, or a listed subset. The report includes positive-class F1 and the always-positive F1."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import chat as C
import examples as E


def main(argv=None):
    ap = argparse.ArgumentParser(prog="run.py score")
    ap.add_argument("--cohort", required=True, help="cohort file or task-labeling dataset folder")
    ap.add_argument("--forecasts", nargs="+", required=True)
    ap.add_argument("--folds", default=None, help="fold file (run.py folds), for --notes test:K or val:K")
    ap.add_argument("--notes", default="all", help="all | test:K | val:K | list:PATH (one PMCID per line)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--bootstrap", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = E.load(args.cohort)
    ids = E.note_ids(recs, E.read_folds(args.folds) if args.folds else None, args.notes)
    ids = ids[:args.limit] if args.limit else ids
    E.references(recs, ids, out / "references.jsonl")
    forecasts = [Path(f).resolve() for f in args.forecasts]
    if args.notes != "all" or args.limit:
        # model_statistics/run.py refuses forecasts for notes outside the references, so a subset
        # is scored with forecast files cut to the same notes.
        keep, cut = set(ids), []
        for i, f in enumerate(forecasts):
            d = out / "forecasts_subset" / str(i)
            d.mkdir(parents=True, exist_ok=True)
            with open(f, encoding="utf-8") as src:
                rows = [line for line in src if line.strip() and json.loads(line)["pmcid"] in keep]
            (d / f.name).write_text("".join(rows), encoding="utf-8")
            cut.append(d / f.name)
        forecasts = cut
    cmd = [sys.executable, str(E.ROOT / "model_statistics" / "run.py"),
           "--references", str((out / "references.jsonl").resolve()),
           "--forecasts", *[str(f) for f in forecasts], "--output-dir", str(out.resolve())]
    cmd += ["--strict"] if args.strict else []
    cmd += ["--bootstrap"] if args.bootstrap else []
    subprocess.run(cmd, check=True, cwd=E.ROOT)

    with open(out / "per_model.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    summary = [dict(model=r["model"], effort=r["effort"], task=r["task"], population=r["population"],
                    f1=r["f1"], always_positive_f1=r["always_positive_f1"], tp=r["tp"], fp=r["fp"],
                    fn=r["fn"], eligible=r.get("eligible"), usable=r.get("usable"))
               for r in rows if r["analysis"] == "binary"]
    C.write_json(out / "binary_summary.json", summary)
    for r in summary:
        print(f'{r["model"]:40s} {r["effort"]:12s} {r["task"]:14s} {r["population"]:10s} '
              f'F1={float(r["f1"] or 0):.4f}  always-positive F1={float(r["always_positive_f1"] or 0):.4f}')
