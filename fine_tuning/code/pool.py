"""Pool the held-out folds of a fine-tuned model and compare it with zero-shot on the same notes.

For each binary outcome, over the held-out notes of every fold:
  - decoded F1: the answer as model_statistics reads it (inputs.value_for, non-strict);
  - tuned F1: P(1) >= a cutoff chosen on that fold's validation notes with the rule of the TF-IDF
    baseline (baselines/code/forecast.py binary_forecast: the highest cutoff reaching maximum F1);
    not for acute liver failure or acute lung injury, which have too few validation positives;
  - AUPRC and AUROC of P(1).
The comparator is a zero-shot run of the same base model with P(1) (`run.py infer --p1`), with its
own cutoff chosen on the same validation notes. Further runs given with --also are listed with
decoded F1 only. Differences get a paired bootstrap over notes (95% percentile intervals).
"""
import argparse
import json
from pathlib import Path

import numpy as np

import examples as E
from model_statistics.pipeline import inputs as MI

TASKS = [(E.TASK_OF[p], E.FIELD[p]) for p in E.BINARY]
NAMES = {t for t, _ in TASKS}
NO_TUNE = {"alf", "ali"}


def read(path, keep=None):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["task"] in NAMES and (keep is None or r["pmcid"] in keep):
                out[(r["task"], r["pmcid"])] = r
    return out


def decoded(row, task):
    return MI.value_for(task, row, row["model"], False)[0] == 1


def cutoff(y, s):
    """The TF-IDF baseline's rule (baselines/code/forecast.py binary_forecast) on validation scores."""
    from sklearn.metrics import precision_recall_curve
    if not y.any():
        return np.inf
    precision, recall, cuts = precision_recall_curve(y, s)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(cuts[np.flatnonzero(f1 == f1.max())[-1]])


def f1(y, p):
    tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
    return dict(f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0, tp=tp, fp=fp, fn=fn,
                predicted_yes=int(p.sum()))


def renamed(row, model, prediction=None):
    r = dict(row, model=model, custom_id=f"{model}__{row['effort']}__{row['task']}__{row['pmcid']}")
    if prediction is not None:  # a P(1) cutoff decision replaces the decoded answer
        r.update(parsed_prediction=int(prediction), valid_output=True)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(prog="run.py pool")
    ap.add_argument("--cohort", required=True, help="cohort file or task-labeling dataset folder")
    ap.add_argument("--folds", required=True, help="fold file used for training (run.py folds)")
    ap.add_argument("--runs", required=True,
                    help="fold run folder with {k} for the fold, e.g. runs/sft_qwen3.5-9b_f{k}; each holds "
                         "split.json, val/forecasts.jsonl and test/forecasts.jsonl")
    ap.add_argument("--zero-shot", required=True, help="zero-shot forecasts with P(1) for every note")
    ap.add_argument("--also", action="append", default=[], metavar="NAME=FILE",
                    help="another forecast file, listed with decoded F1 only (repeatable)")
    ap.add_argument("--name", required=True, help="model name of the exported rows (NAME-sft, NAME-sft-tuned, NAME-tuned)")
    ap.add_argument("--label", default=None, help="title of the printed table")
    ap.add_argument("--fold-ids", type=int, nargs="*", help="default: every fold with held-out forecasts")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--out", required=True)
    ap.add_argument("--export", help="folder for the pooled held-out forecasts (for baselines/run.py --compare)")
    ap.add_argument("--keep", help="score and export only the held-out notes listed in this file (one PMCID per "
                                   "line); cutoffs are still chosen on each fold's full validation notes")
    args = ap.parse_args(argv)
    from sklearn.metrics import average_precision_score, roc_auc_score

    keep = set(Path(args.keep).read_text().split()) if args.keep else None
    run = lambda k: Path(args.runs.format(k=k))
    assign = E.read_folds(args.folds)
    folds = args.fold_ids if args.fold_ids is not None else [
        k for k in sorted(set(assign.values())) if (run(k) / "test" / "forecasts.jsonl").exists()]
    if not folds:
        raise SystemExit("no held-out forecasts yet")
    recs = E.load(args.cohort)
    labels = {r["pmcid"]: r["labels"] for r in recs}
    zs = read(args.zero_shot)
    also = {}
    for spec in args.also:
        name, path = spec.split("=", 1)
        also[name] = read(path)

    pool = {t: {k: [] for k in ("y", "fold", "ft_p", "ft_dec", "ft_tuned", "zs_p", "zs_dec", "zs_tuned",
                                *[f"also_{n}" for n in also])} for t, _ in TASKS}
    cutoffs, checks = {}, {}
    export = {s: [] for s in ("sft", "sft-tuned", "zs", "zs-tuned")}
    for k in folds:
        train, test = E.split_ids(assign, k)
        _, val = E.validation_split(recs, train)
        split = json.loads((run(k) / "split.json").read_text())
        if sorted(split["val"]) != val:
            raise ValueError(f"fold {k}: the run's validation split differs from the fold file's")
        ft_val = read(run(k) / "val/forecasts.jsonl", set(val))
        ft_test = read(run(k) / "test/forecasts.jsonl", set(test))
        # Decoded counts must equal model_statistics on this fold (run.py score --notes test:K).
        summary = run(k) / "test_score" / "binary_summary.json"
        if summary.exists():
            theirs = {d["task"]: d for d in json.loads(summary.read_text()) if d["population"] == "eligible"}
            checks[k] = {}
            for task, field in TASKS:
                ids = [i for i in test if labels[i][field] in (0, 1)]
                y = np.array([labels[i][field] == 1 for i in ids])
                mine = f1(y, np.array([decoded(ft_test[task, i], task) for i in ids]))
                checks[k][task] = [mine[c] for c in ("tp", "fp", "fn")] == [int(theirs[task][c]) for c in ("tp", "fp", "fn")]
        for task, field in TASKS:
            vids = [i for i in val if labels[i][field] in (0, 1)]
            tids = [i for i in test if labels[i][field] in (0, 1) and (keep is None or i in keep)]
            yv = np.array([labels[i][field] == 1 for i in vids])
            c_ft = cutoff(yv, np.array([ft_val[task, i]["p1"] for i in vids]))
            c_zs = cutoff(yv, np.array([zs[task, i]["p1"] for i in vids]))
            cutoffs[f"{task}_f{k}"] = dict(ft=c_ft, zs=c_zs, val_positives=int(yv.sum()))
            P = pool[task]
            P["y"] += [labels[i][field] == 1 for i in tids]
            P["fold"] += [k] * len(tids)
            P["ft_p"] += [ft_test[task, i]["p1"] for i in tids]
            P["zs_p"] += [zs[task, i]["p1"] for i in tids]
            P["ft_dec"] += [decoded(ft_test[task, i], task) for i in tids]
            P["zs_dec"] += [decoded(zs[task, i], task) for i in tids]
            for n, rows in also.items():
                P[f"also_{n}"] += [decoded(rows[task, i], task) for i in tids]
            P["ft_tuned"] += [ft_test[task, i]["p1"] >= c_ft for i in tids]
            P["zs_tuned"] += [zs[task, i]["p1"] >= c_zs for i in tids]
            for i in test:
                if keep is not None and i not in keep:
                    continue
                export["sft"].append(renamed(ft_test[task, i], args.name + "-sft"))
                export["zs"].append(zs[task, i])
                if task not in NO_TUNE:
                    export["sft-tuned"].append(renamed(ft_test[task, i], args.name + "-sft-tuned",
                                                       ft_test[task, i]["p1"] >= c_ft))
                    export["zs-tuned"].append(renamed(zs[task, i], args.name + "-tuned", zs[task, i]["p1"] >= c_zs))

    rng = np.random.default_rng(args.seed)
    result = dict(name=args.name, folds_file=str(args.folds), runs=args.runs, zero_shot=str(args.zero_shot),
                  keep=args.keep, kept_notes=len(keep) if keep else None, folds=folds,
                  decoded_matches_scorer=checks, cutoffs=cutoffs, draws=args.draws, seed=args.seed, tasks={})
    for task, _ in TASKS:
        P = {k: np.array(v) for k, v in pool[task].items()}
        y, n = P["y"].astype(bool), len(P["y"])
        tune = task not in NO_TUNE
        both = 0 < int(y.sum()) < n  # a subset can lack positives; then no AUPRC/AUROC
        row = dict(notes=n, positives=int(y.sum()),
                   always_yes=f1(y, np.ones(n, bool)),
                   ft_decoded=f1(y, P["ft_dec"].astype(bool)), zs_decoded=f1(y, P["zs_dec"].astype(bool)),
                   also_decoded={a: f1(y, P[f"also_{a}"].astype(bool)) for a in also},
                   ft_tuned=f1(y, P["ft_tuned"].astype(bool)) if tune else None,
                   zs_tuned=f1(y, P["zs_tuned"].astype(bool)) if tune else None,
                   ft_auprc=average_precision_score(y, P["ft_p"]) if both else None,
                   zs_auprc=average_precision_score(y, P["zs_p"]) if both else None,
                   ft_auroc=roc_auc_score(y, P["ft_p"]) if both else None,
                   zs_auroc=roc_auc_score(y, P["zs_p"]) if both else None)
        # Paired bootstrap over notes: fine-tuned minus zero-shot.
        idx = rng.integers(0, n, size=(args.draws, n))
        yb = y[idx]

        def f1b(pred):
            pb = pred.astype(bool)[idx]
            tp, fp, fn = (yb & pb).sum(1), (~yb & pb).sum(1), (yb & ~pb).sum(1)
            d = 2 * tp + fp + fn
            return np.divide(2 * tp, d, out=np.zeros(len(d)), where=d > 0)

        pairs = {"decoded_f1": ("ft_dec", "zs_dec")}
        if tune:
            pairs["tuned_f1"] = ("ft_tuned", "zs_tuned")
        diffs = {name: f1b(P[a]) - f1b(P[b]) for name, (a, b) in pairs.items()}
        ap_diff = []
        for j in range(args.draws):
            s = idx[j]
            if 0 < yb[j].sum() < n:
                ap_diff.append(average_precision_score(yb[j], P["ft_p"][s]) - average_precision_score(yb[j], P["zs_p"][s]))
        if both:
            diffs["auprc"] = np.array(ap_diff)
        point = dict(decoded_f1=row["ft_decoded"]["f1"] - row["zs_decoded"]["f1"])
        if both:
            point["auprc"] = row["ft_auprc"] - row["zs_auprc"]
        if tune:
            point["tuned_f1"] = row["ft_tuned"]["f1"] - row["zs_tuned"]["f1"]
        row["ft_minus_zs"] = {m: dict(diff=point[m], ci95=np.percentile(d, [2.5, 97.5]).tolist())
                              for m, d in diffs.items()}
        result["tasks"][task] = row

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    if args.export:
        d = Path(args.export)
        d.mkdir(parents=True, exist_ok=True)
        for name, rows in export.items():
            with open(d / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("exported", {k: len(v) for k, v in export.items()}, "to", d)
    pc = lambda x: "    -" if x is None else f"{100 * x:5.1f}"
    label = args.label or args.name
    print(f"{label}" + (f" on {len(keep)} listed notes ({args.keep})" if keep else "")
          + f", held-out folds {folds}; decoded counts match model_statistics:",
          all(all(v.values()) for v in checks.values()) if checks else "not checked")
    names = list(also)
    print(f"{'outcome':14s} {'pos/n':>9s} | decoded F1: {'ft':>5s} {'zs':>5s} "
          + "".join(f"{a[:5]:>6s}" for a in names) + f" {'yes':>5s} |"
          f" tuned F1: {'ft':>5s} {'zs':>5s} | AUPRC {'ft':>5s} {'zs':>5s} | ft-zs tuned F1 [95%]    ft-zs AUPRC [95%]")
    for task, r in result["tasks"].items():
        d = r["ft_minus_zs"]
        tf = d.get("tuned_f1")
        tcell = f"{100 * tf['diff']:+5.1f} [{100 * tf['ci95'][0]:+5.1f},{100 * tf['ci95'][1]:+5.1f}]" if tf else " " * 21
        a = d.get("auprc") or dict(diff=np.nan, ci95=[np.nan, np.nan])
        print(f"{task:14s} {r['positives']:>4d}/{r['notes']:<4d} |             {pc(r['ft_decoded']['f1'])} "
              f"{pc(r['zs_decoded']['f1'])} " + "".join(f"{pc(r['also_decoded'][n]['f1']):>6s}" for n in names)
              + f" {pc(r['always_yes']['f1'])} |           {pc(r['ft_tuned'] and r['ft_tuned']['f1'])} "
              f"{pc(r['zs_tuned'] and r['zs_tuned']['f1'])} |       {pc(r['ft_auprc'])} {pc(r['zs_auprc'])} | "
              f"{tcell}   {100 * a['diff']:+5.1f} [{100 * a['ci95'][0]:+5.1f},{100 * a['ci95'][1]:+5.1f}]")
