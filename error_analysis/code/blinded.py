"""Blinded review of errors that only one of two settings made.

  sample  draw the errors, shuffle them and write chunk_*.jsonl (what a reviewer sees) and key.jsonl
  report  merge the reviewers' labels with the key and count the categories per outcome and setting

The chunks hold the discharge note and the error but not which setting made it. Reviewers, human or
model, follow prompts/blinded_review.txt and write one JSON line per item:
{"id", "category", "evidence", "reason", "confidence", "prediction"}."""

import argparse
import collections
import json
import random
from pathlib import Path

import loaders as L
from loaders import BINARY

OUTCOMES = {
    "sepsis": "sepsis or septic shock during the current admission",
    "mortality": "death before discharge from the current admission",
    "aof": "at least one acute organ failure during the current admission: acute heart failure, acute lung "
           "injury, acute kidney injury or acute liver failure",
    "major_surgery": "a major operating-room procedure during the current admission",
}
ORDER = ["real_error", "real_miss", "near_miss", "judge_error", "label_error", "reference_issue",
         "defensible", "unclear"]


def sample(argv):
    ap = argparse.ArgumentParser(prog="run.py blinded sample")
    ap.add_argument("--cohort", required=True, help="cohort file or task-labeling dataset folder")
    ap.add_argument("--first", required=True, metavar="NAME=PATH[#MODEL:EFFORT]")
    ap.add_argument("--second", required=True, metavar="NAME=PATH[#MODEL:EFFORT]")
    ap.add_argument("--first-judge", metavar="PATH[#MODEL:EFFORT]", help="diagnosis-judge run of the first set")
    ap.add_argument("--second-judge", metavar="PATH[#MODEL:EFFORT]")
    ap.add_argument("--tasks", nargs="+", default=["sepsis", "mortality", "aof"], choices=list(OUTCOMES))
    ap.add_argument("--fp-first", type=int, default=40, help="false positives only the first made, per outcome")
    ap.add_argument("--fp-second", type=int, default=25)
    ap.add_argument("--fn-first", type=int, default=99, help="misses only the first made, per outcome")
    ap.add_argument("--fn-second", type=int, default=0)
    ap.add_argument("--dx-first", type=int, default=30, help="reference diagnoses only the first missed")
    ap.add_argument("--dx-second", type=int, default=20)
    ap.add_argument("--note-chars", type=int, default=9000, help="discharge-note characters shown (default 9000)")
    ap.add_argument("--chunk", type=int, default=30, help="items per chunk file (default 30)")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    records = {r["pmcid"]: r for r in L.cohort(args.cohort)}
    a, Fa = L.forecasts(args.first)
    b, Fb = L.forecasts(args.second)
    rng = random.Random(args.seed)
    items, key = [], []

    def add(kind, task, pmcid, group, extra):
        iid = f"E{len(items) + 1:04d}"
        items.append(dict(id=iid, kind=kind, task=task, outcome=OUTCOMES.get(task, "discharge diagnoses"),
                          discharge_note=records[pmcid]["ehr"][:args.note_chars], **extra))
        key.append(dict(id=iid, kind=kind, task=task, pmcid=pmcid, set=group))

    pools = {}
    for t in args.tasks:
        lab = BINARY[t]
        groups = collections.defaultdict(list)
        for p in sorted(records):
            y = records[p]["labels"][lab]
            va, vb = L.binary(Fa.get((t, p))), L.binary(Fb.get((t, p)))
            if y not in (0, 1) or va is None or vb is None or va == vb:
                continue
            if y == 0:
                groups[f"{a}_only_FP" if va == 1 else f"{b}_only_FP"].append(p)
            else:
                groups[f"{a}_only_FN" if va == 0 else f"{b}_only_FN"].append(p)
        pools[t] = {g: len(v) for g, v in groups.items()}
        for group, k in ((f"{a}_only_FP", args.fp_first), (f"{b}_only_FP", args.fp_second),
                         (f"{a}_only_FN", args.fn_first), (f"{b}_only_FN", args.fn_second)):
            if k <= 0:
                continue
            for p in rng.sample(groups[group], min(k, len(groups[group]))):
                fp = group.endswith("FP")
                add("binary_false_positive" if fp else "binary_false_negative", t, p, group,
                    dict(reference_label=records[p]["labels"][BINARY[t]], model_prediction=1 if fp else 0))
    if args.first_judge and args.second_judge and (args.dx_first or args.dx_second):
        J = {}
        for name, spec in ((a, args.first_judge), (b, args.second_judge)):
            J[name] = {p: r for p, r in L.judged(f"{name}={spec}")[1].items() if r.get("status") == "scored"}
        candidates = {f"{a}_only_miss": [], f"{b}_only_miss": []}
        for p in sorted(set(J[a]) & set(J[b])):
            found_a, found_b = L.matched(J[a][p])[1], L.matched(J[b][p])[1]
            candidates[f"{a}_only_miss"] += [(p, i) for i in found_b - found_a]
            candidates[f"{b}_only_miss"] += [(p, i) for i in found_a - found_b]
        pools["diagnosis"] = {g: len(v) for g, v in candidates.items()}
        for group, name, k in ((f"{a}_only_miss", a, args.dx_first), (f"{b}_only_miss", b, args.dx_second)):
            for p, i in rng.sample(candidates[group], min(k, len(candidates[group]))):
                r = J[name][p]
                add("dx_missed_reference", "diagnosis", p, group,
                    dict(missed_reference_diagnosis=r["reference_items"][i],
                         all_reference_diagnoses=r["reference_items"], model_predicted_diagnoses=r["predicted_items"]))
    order = list(range(len(items)))
    rng.shuffle(order)
    items = [items[i] for i in order]
    args.out.mkdir(parents=True, exist_ok=True)
    for c in range(0, len(items), args.chunk):
        with (args.out / f"chunk_{c // args.chunk + 1:02d}.jsonl").open("w", encoding="utf-8") as handle:
            for item in items[c:c + args.chunk]:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (args.out / "key.jsonl").open("w", encoding="utf-8") as handle:
        for k in key:
            handle.write(json.dumps(k) + "\n")
    (args.out / "pools.json").write_text(json.dumps(pools, indent=1) + "\n", encoding="utf-8")
    print("errors only one setting made:", json.dumps(pools))
    print(len(items), "items in", -(-len(items) // args.chunk), "chunks;",
          dict(collections.Counter((k["task"], k["set"]) for k in key)))


def report(argv):
    ap = argparse.ArgumentParser(prog="run.py blinded report")
    ap.add_argument("--out", required=True, type=Path, help="the folder written by `blinded sample`")
    ap.add_argument("--labels", nargs="+", required=True, type=Path,
                    help="label files (JSON lines) or folders of them")
    args = ap.parse_args(argv)
    with (args.out / "key.jsonl").open(encoding="utf-8") as handle:
        key = {k["id"]: k for k in map(json.loads, handle)}
    files = [f for p in args.labels for f in (sorted(p.glob("*.jsonl")) if p.is_dir() else [p])]
    labels = {}
    for f in files:
        with f.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if row["id"] in labels:
                        raise SystemExit(f"{row['id']} is labeled twice.")
                    labels[row["id"]] = row
    unknown = sorted(set(labels) - set(key))
    if unknown:
        raise SystemExit(f"Labels for ids not in the key: {unknown[:5]}")
    merged = {i: {**key[i], **{k: v for k, v in labels[i].items() if k != "id"}} for i in sorted(labels)}
    (args.out / "labels_merged.json").write_text(json.dumps(merged, indent=1, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    counts = collections.defaultdict(collections.Counter)
    for row in merged.values():
        counts[(row["task"], row["set"])][row["category"]] += 1
    md = L.Report()
    md.add(f"Labeled {len(merged)} of {len(key)} items; low confidence: "
           f"{sum(r.get('confidence') == 'low' for r in merged.values())}.\n")
    seen = sorted({c for v in counts.values() for c in v}, key=lambda c: (ORDER.index(c) if c in ORDER else 99, c))
    md.table(["Outcome", "Errors only this setting made", "Labeled"] + seen,
             [[t, s, sum(c.values())] + [c[x] for x in seen] for (t, s), c in sorted(counts.items())])
    (args.out / "report.md").write_text(md.text(), encoding="utf-8")
    print(md.text())


def main(argv=None):
    import sys

    argv = sys.argv[1:] if argv is None else argv
    commands = {"sample": sample, "report": report}
    if not argv or argv[0] not in commands:
        print(__doc__)
        raise SystemExit(2 if argv and argv[0] not in ("-h", "--help") else 0)
    commands[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
