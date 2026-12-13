"""Fit admission-only comparators and score out-of-fold predictions."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from sklearn import __version__
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
import forecast as f
from model_statistics.pipeline import inputs, metrics
from judges.pipeline.ledger import data_rows
from zero_shot.pipeline.common import save, sha
from zero_shot.pipeline.inputs import source_file


def mask(path, cases):
    if not path:
        return np.zeros(len(cases), dtype=bool)
    if path.suffix == ".json":
        from zero_shot.pipeline.common import load
        ids = list(load(path)["flags"])
    elif path.suffix == ".jsonl":
        ids = [inputs.case_id(row) for row in data_rows(path)]
    else:
        ids = path.read_text(encoding="utf-8-sig").split()
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(cases):
        raise ValueError("Expected unique cohort IDs, one per line.")
    selected = set(ids)
    return np.array([key in selected for key in cases])


def intervals(score):
    """Percentile intervals over admissions, including the true-negative cell."""
    n = score["eligible"]
    if not n:
        return None
    counts = [score[k] for k in ("tp", "fp", "fn")]
    rng = np.random.default_rng(20261205)
    draws = rng.multinomial(n, np.array(counts + [n - sum(counts)]) / n, size=50000)
    tp, fp, fn = draws[:, :3].T
    def interval(num, den):
        values = np.divide(num, den, out=np.zeros_like(num, float), where=den > 0)
        return np.percentile(values, [2.5, 97.5]).tolist()
    return dict(precision=interval(tp, tp + fp), recall=interval(tp, tp + fn),
                f1=interval(2 * tp, 2 * tp + fp + fn))


def compare(y, pred, other):
    """Paired admission bootstrap, preserving joint error patterns."""
    def counts(p):
        return np.column_stack((y & p, ~y & p, y & ~p)).astype(int)

    def score(rows):
        tp, fp, fn = rows.T
        d = 2 * tp + fp + fn
        return np.divide(2 * tp, d, out=np.zeros_like(d, float), where=d > 0)

    joint = np.column_stack((counts(pred), counts(other)))
    patterns, freq = np.unique(joint, axis=0, return_counts=True)
    rng = np.random.default_rng(20261205)
    draws = rng.multinomial(len(y), freq / len(y), size=50000) @ patterns
    delta = score(draws[:, :3]) - score(draws[:, 3:])
    return dict(paired_n=len(y), f1_difference=float(score(joint[:, :3].sum(0)) -
                                                      score(joint[:, 3:].sum(0))),
                ci95=np.percentile(delta, [2.5, 97.5]).tolist())


def fit(cohort, tasks, include, holdout, extra):
    ids = list(cohort)
    rows = list(cohort.values())
    notes = np.array([r["admission_note"] for r in rows], object)
    labels = {t: np.array([metrics.binary_reference(t, r) for r in rows]) for t in tasks}
    outcomes = {t: np.zeros(len(rows), bool) for t in tasks}
    folds = np.full(len(rows), -1)
    details = []
    if extra:
        days = np.array([metrics.pod_reference(r, s) if s else -2
                         for r, s in zip(rows, labels["major_surgery"])])
        estimates = {name: np.full(len(rows), -2) for name in ("ridge", "mode", "median")}
        codes = [f.code_set(r["icd_10_cm_codes"]) for r in rows]
        predicted = {"ridge": [], "frequency": []}
        actual = []
        buckets = {key: Counter() for key in ("0", "1-4", "5-19", "20-49", "50+")}
    if holdout.any():
        splits = [(np.flatnonzero(~holdout), np.flatnonzero(holdout))]
    else:
        splits = KFold(n_splits=5, shuffle=True, random_state=42).split(notes)
    for fold, (train, test) in enumerate(splits):
        train, test = train[include[train]], test[include[test]]
        if not len(train) or not len(test):
            raise ValueError("Empty training or test partition.")
        folds[test] = fold
        vectorizer = f.vectorizer()
        x = vectorizer.fit_transform(notes[train])
        z = vectorizer.transform(notes[test])
        thresholds = {}
        for task, y in labels.items():
            eligible = y[train] >= 0
            if np.bincount(y[train][eligible], minlength=2).min() < 3:
                raise ValueError(f"{task} needs three training examples of each class.")
            outcomes[task][test], thresholds[task] = f.binary_forecast(
                notes, y, train[eligible], test, x[eligible], z)
        if extra:
            known = days[train] >= 0
            target = days[train][known]
            estimates["mode"][test] = np.bincount(target).argmax()
            estimates["median"][test] = int(np.floor(np.median(target) + 0.5))
            ridge = Ridge(alpha=1, solver="lsqr").fit(x[known], target)
            estimates["ridge"][test] = np.maximum(0, np.floor(ridge.predict(z) + 0.5))
            training = [codes[i] for i in train]
            counts = Counter(c for group in training for c in group)
            n = int(np.median(list(map(len, training))))
            top = set(sorted(counts, key=lambda c: (-counts[c], c))[:n])
            predictions = f.ridge_codes(x, z, training)
            predicted["ridge"].extend(predictions)
            predicted["frequency"].extend([top] * len(test))
            for i, pred in zip(test, predictions, strict=True):
                actual.append(codes[i])
                for c in codes[i] | pred:
                    k = counts[c]
                    band = "0" if not k else "1-4" if k < 5 else "5-19" if k < 20 else "20-49" if k < 50 else "50+"
                    buckets[band].update(reference=int(c in codes[i]), predicted=int(c in pred),
                                         tp=int(c in codes[i] and c in pred))
        details.append(dict(fold=fold, train=len(train), test=len(test),
                            vocabulary=x.shape[1], thresholds=thresholds))
        print(f"Finished fold {fold + 1}", flush=True)
    scored = folds >= 0
    scores = {}
    for task, y in labels.items():
        use = scored & (y >= 0)
        scores[task] = f.binary_metrics(y[use] == 1, outcomes[task][use])
        scores[task]["always_positive"] = f.binary_metrics(y[use] == 1, np.ones(use.sum(), bool))
    if extra:
        for name, values in estimates.items():
            gated = np.where(outcomes["major_surgery"], values, -2)
            scores["pod_" + name] = dict(
                full_known=f.pod_metrics(days, gated, scored & (days >= 0)),
                positive_known=f.pod_metrics(days, values, scored & (days >= 0)),
                full_known_and_nonsurgery=f.pod_metrics(days, gated, scored & (days != -1)))
        for name, values in predicted.items():
            scores["icd_" + name] = f.icd_metrics(actual, values)
        scores["icd_ridge_by_training_frequency"] = buckets
        if include.all() and not holdout.any():
            # Descriptive constants use the evaluation cohort itself.
            counts = Counter(c for group in codes for c in group)
            top = sorted(counts, key=lambda c: (-counts[c], c))[:3]
            scores["descriptive_constants"] = dict(
                categories=top, icd=f.icd_metrics(codes, [set(top)] * len(codes)),
                day_seven=f.pod_metrics(days, np.full(len(rows), 7), days >= 0))
    result = dict(scores=scores, splits=details, scikit_learn=__version__,
                  folds=dict(zip(ids, folds.tolist())))
    return result, outcomes, labels, scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy-runs", type=Path, help="Only summarize existing admission-copy runs")
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--hpi-labels", type=Path)
    parser.add_argument("--sepsis-labels", type=Path)
    parser.add_argument("--exclude", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--tasks", choices=metrics.BINARY, nargs="+",
                        help="Only fit the specified binary tasks, skipping POD and ICD.")
    parser.add_argument("--forecasts", type=Path, nargs="+")
    parser.add_argument("--compare", nargs=2, metavar=("MODEL", "EFFORT"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.copy_runs:
        from admission_copy import section_overlap
        save(args.output, section_overlap(args.cohort, args.copy_runs))
        return
    if bool(args.forecasts) != bool(args.compare):
        parser.error("Supply --forecasts and --compare together.")
    cohort = {r["pmcid"]: r for r in f.read_cohort(args.cohort)}
    hashes = {"cohort": sha(source_file(args.cohort))}
    for path, key in ((args.hpi_labels, "hpi"), (args.sepsis_labels, "sepsis")):
        if path:
            hashes[key] = inputs.apply_hpi_labels(cohort, path, sepsis_only=key == "sepsis")["sha256"]
    for name in ("exclude", "holdout"):
        if path := getattr(args, name):
            hashes[name] = sha(path)
    result, predictions, labels, scored = fit(
        cohort, args.tasks or metrics.BINARY, ~mask(args.exclude, cohort),
        mask(args.holdout, cohort), not args.tasks)
    result["input_hashes"] = hashes
    result["binary_ci95"] = {k: intervals(result["scores"][k]) for k in labels}
    if args.compare:
        forecasts, files = inputs.forecasts(args.forecasts, cohort, False)
        result.update(comparator=args.compare, forecasts=files, paired={})
        for task, y in labels.items():
            group = forecasts.get((task, *args.compare))
            if not group:
                continue
            other = np.array([group[k][0] if k in group and group[k][1] else -1 for k in cohort])
            use = scored & (y >= 0) & (other >= 0)
            if use.any():
                result["paired"][task] = compare(y[use] == 1, predictions[task][use], other[use] == 1)
        if not result["paired"]:
            parser.error("No usable overlapping forecasts for this setting.")
    save(args.output, result)


if __name__ == "__main__":
    main()
