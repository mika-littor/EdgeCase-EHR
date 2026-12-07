"""Scoring rules for the paper's deterministic and judged outcomes."""

from collections import Counter
from math import sqrt
from statistics import mean, median
import unicodedata

from judges.pipeline.scoring import divide
from task_labeling.pipeline.dataset import icd_category, pooled_organ
from task_labeling.pipeline.scalar_parsers import ORGAN

BINARY = {
    "mortality": "in_hospital_mortality",
    "major_surgery": "operating_room_surgery",
    "sepsis": "sepsis",
    **{name.lower(): column for name, column in ORGAN.items()},
    "aof": "pooled_acute_organ_failure",
}
POD = ("pod_all", "pod_positive")
SET_TASKS = ("icd_codes", "diagnosis_text")
TASKS = (*BINARY, *POD, *SET_TASKS, "conclusions")


def integer(value):
    if isinstance(value, str) and (
        value == "-1" or value.isascii() and value.isdecimal()
    ):
        value = int(value)
    if type(value) is not int:
        raise ValueError(f"Expected an integer label, got {value!r}")
    return value


def binary_reference(task, label):
    if task == "aof":
        components = [binary_reference(name.lower(), label) for name in ORGAN]
        value = pooled_organ(components)
        frozen = label.get(BINARY[task])
        if frozen is not None and frozen != "" and integer(frozen) != value:
            raise ValueError(
                "The saved pooled AOF label disagrees with the four components."
            )
        return value
    value = integer(label[BINARY[task]])
    allowed = {0, 1} if task in ("major_surgery", "mortality") else {-1, 0, 1}
    if value not in allowed:
        raise ValueError(f"Unexpected reference label for {task}.")
    return value


def pod_reference(row, surgery):
    value = row["postoperative_day_of_discharge"]
    if value in (None, "", "None"):
        if surgery == 0:
            return None
        raise ValueError("A surgery-positive POD reference must be a day or -1.")
    day = integer(value)
    if surgery != 1 or day < -1:
        raise ValueError("Inconsistent postoperative day and surgery reference.")
    return day


def summarize(gold, entries):
    usable = {
        case: entries[case][0] for case in gold if case in entries and entries[case][1]
    }
    saved = gold.keys() & entries.keys()
    counts = dict(
        eligible=len(gold),
        saved=len(saved),
        usable=len(usable),
        invalid=len(saved) - len(usable),
        missing=len(gold) - len(saved),
        recovered=sum(entries[case][2] for case in usable),
        coverage=divide(len(usable), len(gold)),
    )
    return counts, usable


def binary(gold, usable):
    pairs = Counter((gold[case], value) for case, value in usable.items())
    tp, fp, tn, fn = (pairs[pair] for pair in ((1, 1), (0, 1), (0, 0), (1, 0)))
    recall, specificity = divide(tp, tp + fn), divide(tn, tn + fp)
    return dict(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        gold_positive=sum(gold.values()),
        always_positive_f1=divide(
            2 * sum(gold.values()), len(gold) + sum(gold.values())
        ),
        predicted_positive=tp + fp,
        accuracy=divide(tp + tn, len(usable)),
        correct_per_eligible=divide(tp + tn, len(gold)),
        precision=divide(tp, tp + fp),
        recall=recall,
        specificity=specificity,
        f1=divide(2 * tp, 2 * tp + fp + fn),
        balanced_accuracy=(
            mean((recall, specificity))
            if recall is not None and specificity is not None
            else None
        ),
    )


def normalize(name):
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split()).strip(" .")


def item_set(task, items):
    convert = icd_category if task == "icd_codes" else normalize
    return {convert(value) for value in items}


def overlap(tp, fp, fn, exact, scored, eligible):
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        exact_sets=exact,
        micro_precision=divide(tp, tp + fp),
        micro_recall=divide(tp, tp + fn),
        micro_f1=divide(2 * tp, 2 * tp + fp + fn),
        exact_set_accuracy=divide(exact, scored),
        exact_sets_per_eligible=divide(exact, eligible),
    )


def sets(task, gold, usable):
    tp = fp = fn = exact = 0
    for case, value in usable.items():
        pred, ref = item_set(task, value), gold[case]
        tp += len(pred & ref)
        fp += len(pred - ref)
        fn += len(ref - pred)
        exact += pred == ref
    return {
        **overlap(tp, fp, fn, exact, len(usable), len(gold)),
        "reference_items": sum(map(len, gold.values())),
        "usable_empty_lists": sum(not value for value in usable.values()),
    }


def pod(gold, usable):
    day_errors = [
        value - gold[case]
        for case, value in usable.items()
        if value is not None and gold[case] is not None
    ]
    count = len(day_errors)
    absolute_errors = [abs(value) for value in day_errors]
    exact = sum(value == gold[case] for case, value in usable.items())
    none_count = sum(value is None for value in gold.values())
    known_days = len(gold) - none_count
    correct_none = sum(
        value is None and gold[case] is None for case, value in usable.items()
    )
    return dict(
        exact_outcomes=exact,
        exact_per_eligible=divide(exact, len(gold)),
        exact_per_usable=divide(exact, len(usable)),
        always_none_accuracy=divide(none_count, len(gold)),
        predicted_none=sum(value is None for value in usable.values()),
        known_days=known_days,
        numeric_pairs=count,
        numeric_coverage=divide(count, known_days),
        exact_numeric_day=divide(day_errors.count(0), count),
        within_1_day=divide(
            correct_none + sum(value <= 1 for value in absolute_errors), len(gold)
        ),
        within_2_days=divide(
            correct_none + sum(value <= 2 for value in absolute_errors), len(gold)
        ),
        mae_days=mean(absolute_errors) if count else None,
        median_ae_days=median(absolute_errors) if count else None,
        rmse_days=sqrt(mean(value * value for value in day_errors)) if count else None,
    )


def generation(usable):
    lengths = [len(value) for value in usable.values()]
    return dict(
        usable_empty_lists=lengths.count(0),
        generated_statements=sum(lengths),
        mean_statements=mean(lengths) if lengths else None,
        median_statements=median(lengths) if lengths else None,
    )
