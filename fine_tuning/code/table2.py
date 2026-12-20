"""Table 2 values for one fine-tuned model.

concat: pool the held-out test forecasts of every fold into one file under one model name, so
`run.py score --notes all` scores LOS/POD, ICD-10-CM categories and diagnosis names over the cohort.
report: print the Table 2 values (two decimals) and the paired fine-tuned-minus-zero-shot bootstrap
from `run.py pool`, next to the zero-shot values scored the same way.
"""
import argparse
import collections
import json
from pathlib import Path

import examples as E

BIN = ["mortality", "major_surgery", "sepsis", "ahf", "aki", "aof", "alf", "ali"]


def concat(args):
    folds = E.read_folds(args.folds)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen, n = set(), collections.Counter()
    with open(out, "w", encoding="utf-8") as w:
        for k in sorted(set(folds.values())):
            with open(Path(args.runs.format(k=k)) / "test" / "forecasts.jsonl", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    key = (r["task"], r["pmcid"])
                    if key in seen:
                        raise ValueError(f"{key} appears in two folds")
                    seen.add(key)
                    n[r["task"]] += 1
                    r["model"] = args.name
                    w.write(json.dumps(r) + "\n")
    print("pooled rows by task:", dict(sorted(n.items())))
    missing = {t: n[t] for t in BIN if n[t] != len(folds)}
    if missing:
        raise ValueError(f"expected {len(folds)} rows per binary task, got {missing}")


def one(pm, task, analysis, population=None):
    got = [r for r in pm if r["task"] == task and r["analysis"] == analysis
           and (population is None or r["population"] == population)]
    if len(got) != 1:
        raise ValueError(f"{task} {analysis} {population}: {len(got)} rows")
    return got[0]


def pc(x):
    return "–" if x is None else f"{100 * float(x):.2f}"


def per_model(path, effort=None):
    rows = json.loads(Path(path).read_text())["per_model"]
    rows = [r for r in rows if effort is None or r["effort"] == effort]
    if len({(r["model"], r["effort"]) for r in rows}) != 1:
        raise ValueError(f"{path}: expected one setting (use --zero-shot-effort)")
    return rows


def report(args):
    ft = per_model(args.fine_tuned)
    zs = per_model(args.zero_shot, args.zero_shot_effort)
    zs_lists, lists_note = zs, ""
    if args.zero_shot_lists:  # a zero-shot run without S10/S11 takes its lists from another scored run
        zs_lists = per_model(args.zero_shot_lists)
        lists_note = f"; zero-shot lists from {Path(args.zero_shot_lists).parent.name}"
    pool = json.loads(Path(args.pool).read_text())
    T = pool["tasks"]
    zs_title = args.zero_shot_title
    L = [f"# {args.title} fine-tuned: Table 2 values (pooled out-of-fold)", "",
         f"Bootstrap draws: {pool['draws']}, folds {pool['folds']}.", "",
         f"| Table 2 column | Fine-tuned | {zs_title} | Denominator | Note |", "|---|---|---|---|---|"]
    for t, name in [("major_surgery", "Surgery"), ("mortality", "Mortality"), ("sepsis", "Sepsis"), ("aof", "Any AOF")]:
        x = T[t]
        L.append(f"| {name}: tuned F1 | {pc(x['ft_tuned']['f1'])} | {pc(x['zs_tuned']['f1'])} | {x['notes']} eligible, "
                 f"{x['positives']} positive | cutoff from each fold's 15% validation notes |")
    for task, pop, name, note in [
            ("pod_all", "known_days", "LOS/POD exact accuracy, known days (full-arm prompt)", "trained prompt (S9)"),
            ("pod_positive", "known_days", "LOS/POD exact accuracy, known days (surgery-positive arm)",
             "same prompt as S9, rerun on surgery notes"),
            ("pod_all", "including_none", "LOS/POD exact accuracy, full arm incl. no surgery", "")]:
        a, b = one(ft, task, "pod_day", pop), one(zs, task, "pod_day", pop)
        if a["eligible"] != b["eligible"]:
            raise ValueError(f"{task} {pop}: {a['eligible']} vs {b['eligible']} eligible")
        L.append(f"| {name} | {pc(a['exact_per_eligible'])} | {pc(b['exact_per_eligible'])} | {a['eligible']} | {note} |")
    a, b = one(ft, "icd_codes", "icd_categories"), one(zs_lists, "icd_codes", "icd_categories")
    L.append(f"| ICD-10-CM micro-F1 (3-character categories) | {pc(a['micro_f1'])} | {pc(b['micro_f1'])} | {a['eligible']} notes, "
             f"{a['reference_items']} reference codes | usable {a['usable']} / {b['usable']}{lists_note} |")
    a, b = one(ft, "diagnosis_text", "exact_name"), one(zs_lists, "diagnosis_text", "exact_name")
    L.append(f"| Dx micro-F1, exact names (clinical matching: judges/ and run.py dx-bootstrap) | {pc(a['micro_f1'])} | "
             f"{pc(b['micro_f1'])} | {a['eligible']} notes, {a['reference_items']} reference items | "
             f"usable {a['usable']} / {b['usable']}{lists_note} |")
    L += ["", "## Check: model_statistics on the pooled file vs decoded F1 from run.py pool", "",
          "| Outcome | model_statistics F1 | Pooled decoded F1 | Equal |", "|---|---|---|---|"]
    for t in BIN:
        m = one(ft, t, "binary", "eligible")["f1"]
        p = T[t]["ft_decoded"]["f1"]
        L.append(f"| {t} | {pc(m)} | {pc(p)} | {abs(float(m) - p) < 1e-9} |")
    L += ["", f"## Fine-tuned minus {zs_title.lower()}, paired bootstrap, {pool['draws']} draws, seed {pool.get('seed', 20261205)}", "",
          "| Outcome | Decoded F1 | Tuned F1 | AUPRC |", "|---|---|---|---|"]
    for t in BIN:
        m = T[t]["ft_minus_zs"]

        def f(k):
            if not m.get(k):
                return "–"
            lo, hi = m[k]["ci95"]
            return f"{100 * m[k]['diff']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"
        L.append(f"| {t} | {f('decoded_f1')} | {f('tuned_f1')} | {f('auprc')} |")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="run.py table2")
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("concat", help="pool the held-out test forecasts of every fold")
    c.add_argument("--folds", required=True, help="fold file used for training")
    c.add_argument("--runs", required=True, help="fold run folder with {k} for the fold")
    c.add_argument("--name", required=True, help="model name of the pooled rows, e.g. qwen3.5-9b-sft")
    c.add_argument("--out", required=True)
    r = sub.add_parser("report", help="print the Table 2 values")
    r.add_argument("--title", required=True, help="model title, e.g. Qwen3.5-9B")
    r.add_argument("--fine-tuned", required=True, help="per_model.json of the pooled fine-tuned forecasts")
    r.add_argument("--zero-shot", required=True, help="per_model.json of the zero-shot comparator")
    r.add_argument("--zero-shot-effort", default=None, help="effort label of the comparator, if the file has several")
    r.add_argument("--zero-shot-title", default="Zero-shot")
    r.add_argument("--zero-shot-lists", default=None,
                   help="per_model.json with zero-shot ICD-10-CM and diagnosis scores, if the comparator has none")
    r.add_argument("--pool", required=True, help="JSON written by run.py pool")
    args = ap.parse_args(argv)
    (concat if args.command == "concat" else report)(args)
