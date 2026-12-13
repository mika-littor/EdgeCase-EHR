"""Evaluate text-only baselines on the case-report benchmark."""

from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from zero_shot.pipeline.inputs import admission_record, records, source_file
from model_statistics.pipeline import inputs, metrics
from judges.pipeline.ledger import item_list


def read_cohort(path):
    cohort = sorted(records(source_file(path)), key=inputs.case_id)
    if len(cohort) != len({row["pmcid"] for row in cohort}) or not cohort:
        raise ValueError("Expected a nonempty cohort with unique PMCIDs.")
    for row in cohort:
        note, issue = admission_record(row)
        if issue:
            raise ValueError("Ambiguous admission projection for " + row["pmcid"])
        row["admission_note"] = note["admission_note"]
    return cohort


def code_set(field):
    return metrics.item_set("icd_codes", item_list(field))


def vectorizer():
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32
    )


def logistic():
    return LogisticRegression(C=1, solver="liblinear", class_weight="balanced", max_iter=1000)


def binary_forecast(notes, labels, train, test, x_train, x_test):
    inner_labels = labels[train]
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    validation = np.empty(len(train))
    for fit, check in inner.split(train, inner_labels):
        words = vectorizer()
        features = words.fit_transform(notes[train[fit]])
        model = logistic().fit(features, inner_labels[fit])
        validation[check] = model.decision_function(words.transform(notes[train[check]]))
    precision, recall, cutoffs = precision_recall_curve(inner_labels, validation)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    cutoff = cutoffs[np.flatnonzero(f1 == f1.max())[-1]]
    model = logistic().fit(x_train, inner_labels)
    return model.decision_function(x_test) >= cutoff, float(cutoff)


def binary_metrics(actual, predicted):
    tp = int(np.count_nonzero(actual & predicted))
    fp = int(np.count_nonzero(~actual & predicted))
    fn = int(np.count_nonzero(actual & ~predicted))
    return {
        "eligible": len(actual), "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": tp / (tp + fn) if tp + fn else 0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
    }


def pod_metrics(actual, predicted, eligibility):
    observed = actual[eligibility]
    forecasts = predicted[eligibility]
    numeric_refs = observed >= 0
    numeric_forecasts = forecasts >= 0
    errors = np.abs(forecasts - observed)
    numeric_pairs = numeric_refs & numeric_forecasts
    same_kind = numeric_refs == numeric_forecasts
    if not len(observed):
        return {"eligible": 0}
    return {
        "eligible": len(observed),
        "exact": float(np.mean(same_kind & (errors == 0))),
        "within1": float(np.mean(same_kind & (errors <= 1))),
        "within2": float(np.mean(same_kind & (errors <= 2))),
        "mae": float(np.mean(errors[numeric_pairs])) if numeric_pairs.any() else None,
        "numeric_pairs": int(numeric_pairs.sum()),
    }


def icd_metrics(actual, predicted):
    tp = sum(len(a & p) for a, p in zip(actual, predicted, strict=True))
    total_a = sum(map(len, actual))
    total_p = sum(map(len, predicted))
    return {
        "eligible": len(actual), "tp": tp, "fp": total_p - tp, "fn": total_a - tp,
        "precision": metrics.divide(tp, total_p), "recall": metrics.divide(tp, total_a),
        "f1": metrics.divide(2 * tp, total_a + total_p),
        "exact": sum(a == p for a, p in zip(actual, predicted, strict=True)) / len(actual),
    }


def ridge_codes(x_train, x_test, labels):
    classes = sorted(set().union(*labels))
    if not classes:
        return [set() for _ in range(x_test.shape[0])]
    class_id = {code: i for i, code in enumerate(classes)}
    targets = np.zeros((len(labels), len(classes)), dtype=np.float32)
    for i, codes in enumerate(labels):
        targets[i, [class_id[code] for code in codes]] = 1
    kernel = (x_train @ x_train.T).toarray(order="F")
    kernel.flat[::len(labels) + 1] += 1.0
    weights = cho_solve(cho_factor(kernel, overwrite_a=True), targets)
    scores = (x_test @ x_train.T).toarray() @ weights
    n_codes = int(np.median([len(codes) for codes in labels]))
    return [
        {classes[i] for i in indexes}
        for indexes in np.argsort(-scores, axis=1, kind="stable")[:, :n_codes]
    ]
