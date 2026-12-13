"""Appendix K admission-level temporal screen and bootstrap intervals."""

from collections import Counter
import re

from judges.pipeline.ledger import data_rows
from zero_shot.pipeline.inputs import admission_record
from zero_shot.pipeline.sections import sections
from . import metrics

TEMPORAL_RULES = {
    "current_admission_later": r"\b(?:later (?:during|in) (?:this|the current) (?:hospitalization|admission)|later (?:confirmed|diagnosed|developed)|subsequently (?:confirmed|diagnosed|developed|underwent)|during (?:this|the current) (?:hospitalization|admission))\b",
    "later_hospital_day": r"\b(?:hospital|inpatient) day (?:[2-9]|[1-9]\d+)\b",
    "postoperative_day": r"\bpost[\s-]?operative day \d+\b",
    "discharge": r"\b(?:at discharge|on discharge|discharg(?:ed|e) (?:home|to|after|on postoperative|with)|post[\s-]?discharge)\b",
    "inpatient_death": r"\b(?:died|expired|passed away) (?:on hospital day|during (?:this|the current) admission|before discharge|in the hospital)\b",
}


def screen(paths, labels):
    seen, flags = set(), {}
    for path in paths:
        for row in data_rows(path):
            case = row["pmcid"]
            if case not in labels or case in seen:
                raise ValueError(f"Unexpected or repeated admission note: {case}")
            seen.add(case)
            note, issue = admission_record(row)
            if issue:
                raise ValueError(f"Ambiguous admission section projection for {case}")
            fields, _ = sections(note["admission_note"])
            hits = {
                name: [
                    rule
                    for rule, pattern in TEMPORAL_RULES.items()
                    if re.search(pattern, content, re.I)
                ]
                for name, content in fields.items()
            }
            if any(hits.values()):
                flags[case] = {name: rules for name, rules in hits.items() if rules}
    if seen != labels.keys():
        raise ValueError(
            "The temporal screen needs one admission note per reference case."
        )
    return flags


def subgroup_statistics(labels, forecasts, selected, population):
    from .report import forecast_statistics

    retained = {k: v for k, v in labels.items() if k in selected}
    binary = {
        key: {k: v for k, v in cases.items() if k in retained}
        for key, cases in forecasts.items()
        if key[0] in metrics.BINARY
    }
    if not retained:
        return
    for row in forecast_statistics(retained, binary):
        yield dict(row, population=population)


def bootstrap(rows, labels, forecasts, judges):
    """Select the best observed score per endpoint and hold the setting fixed."""
    import numpy as np
    from judges.pipeline.ledger import item_list

    score_keys = {
        "binary": "f1",
        "pod_day": "exact_per_eligible",
        "icd_categories": "micro_f1",
        "exact_name": "micro_f1",
        "diagnosis": "micro_f1",
    }
    selected = {}
    for row in rows:
        metric = score_keys.get(row["analysis"])
        score = row.get(metric)
        if score is None or (row["analysis"] == "binary" and row["population"] != "eligible"):
            continue
        key = row["task"], row["analysis"], row["population"]
        if score > selected.get(key, -1):
            selected[key] = score
    # The original binary table and the revised HPI analyses were resampled in separate runs.
    original_binary = ("major_surgery", "mortality")
    revised_binary = ("sepsis", "aof", "ahf", "ali", "aki", "alf")
    order = {task: index for index, task in enumerate(original_binary + revised_binary)}
    generators = {
        group: np.random.default_rng(20261205)
        for group in (original_binary, revised_binary)
    }
    for row in sorted(rows, key=lambda item: order.get(item["task"], len(order))):
        task, analysis, population = row["task"], row["analysis"], row["population"]
        key = task, analysis, population
        if key not in selected or row[score_keys[analysis]] != selected[key]:
            continue
        if analysis == "binary":
            rng = generators[
                original_binary if task in original_binary else revised_binary
            ]
        else:
            rng = np.random.default_rng(20261205)
        if analysis == "pod_day":
            n = row["eligible"]
            samples = rng.binomial(n, row["exact_per_eligible"], size=50_000) / n
        else:
            if analysis == "binary":
                counts = [
                    (row[field], contrib)
                    for field, contrib in zip(
                        ("tp", "fp", "fn", "tn"),
                        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)),
                    )
                ]
            else:
                group = row["model"], row["effort"]
                contributions = Counter()
                if analysis == "diagnosis":
                    for case in judges["diagnosis", *group].values():
                        if case["status"] == "scored":
                            contributions[
                                tuple(case[k] for k in ("tp", "fp", "fn"))
                            ] += 1
                else:
                    for case, (value, valid, _) in forecasts[task, *group].items():
                        if valid:
                            ref = labels[case]
                            items = (
                                ref.get(
                                    "icd_10_cm_categories", ref.get("icd_10_cm_codes")
                                )
                                if task == "icd_codes"
                                else ref["textual_discharge_diagnoses"]
                            )
                            gold, pred = (
                                metrics.item_set(task, item_list(items)),
                                metrics.item_set(task, value),
                            )
                            contributions[
                                len(gold & pred), len(pred - gold), len(gold - pred)
                            ] += 1
                counts = [(count, c) for c, count in sorted(contributions.items())]
            weights, contributions = map(np.asarray, zip(*counts))
            total = weights.sum()
            probabilities = weights / total
            samples = np.empty(50_000)
            for offset in range(0, len(samples), 1000):
                draws = rng.multinomial(total, probabilities, size=1000)
                tp, fp, fn = (draws @ contributions).T
                den = 2 * tp + fp + fn
                samples[offset : offset + 1000] = np.divide(
                    2 * tp, den, out=np.zeros(1000), where=den != 0
                )
        lo, hi = np.percentile(samples, (2.5, 97.5))
        row.update(
            ci_metric=score_keys[analysis], ci_lower=float(lo), ci_upper=float(hi)
        )
