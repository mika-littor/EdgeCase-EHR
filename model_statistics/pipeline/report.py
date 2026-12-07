"""Build per-setting score rows and write the submission's statistics exports."""

import csv
from collections import Counter
from functools import lru_cache

from judges.pipeline.ledger import item_list
from judges.pipeline.protocols import RECALL
from judges.pipeline.scoring import recall_metrics
from zero_shot.pipeline.common import save

from . import metrics


def forecast_statistics(labels, groups):
    @lru_cache(maxsize=None)
    def reference_population(task):
        if task in metrics.BINARY:
            all_labels = {
                case: metrics.binary_reference(task, row)
                for case, row in labels.items()
            }
            gold = {case: value for case, value in all_labels.items() if value != -1}
            return set(labels), gold
        if task in metrics.POD:
            surgery = {
                case: metrics.binary_reference("major_surgery", row)
                for case, row in labels.items()
            }
            planned = {
                case for case, yes in surgery.items() if task == "pod_all" or yes == 1
            }
            days = {
                case: metrics.pod_reference(labels[case], surgery[case])
                for case in planned
            }
            return planned, {case: day for case, day in days.items() if day != -1}
        if task == "conclusions":
            return set(labels), dict.fromkeys(labels)
        gold = {}
        for case, row in labels.items():
            if task == "icd_codes":
                items = row.get("icd_10_cm_categories", row.get("icd_10_cm_codes"))
            else:
                items = row["textual_discharge_diagnoses"]
            gold[case] = metrics.item_set(task, item_list(items))
        return set(labels), gold

    for (task, model, effort), entries in sorted(groups.items()):
        planned, gold = reference_population(task)
        if entries.keys() - planned:
            raise ValueError(
                f"{model}:{effort} has forecasts outside the {task} routing cohort."
            )
        identity = dict(model=model, effort=effort, task=task, planned=len(planned))
        if task in metrics.POD:
            known = {case: value for case, value in gold.items() if value is not None}
            populations = [("known_days", known)]
            if task == "pod_all":
                populations.insert(0, ("including_none", gold))
            for population, subset in populations:
                coverage, usable = metrics.summarize(subset, entries)
                base = dict(
                    identity,
                    population=population,
                    excluded_unknown_reference=len(planned) - len(gold),
                    excluded_none_reference=len(gold) - len(subset),
                    **coverage,
                )
                yield dict(base, analysis="pod_day", **metrics.pod(subset, usable))
                yield dict(
                    base,
                    analysis="pod_surgery",
                    **metrics.binary(
                        {case: int(day is not None) for case, day in subset.items()},
                        {case: int(day is not None) for case, day in usable.items()},
                    ),
                )
            continue
        coverage, usable = metrics.summarize(gold, entries)
        base = dict(
            identity,
            population="eligible",
            excluded_reference=len(planned) - len(gold),
            **coverage,
        )
        if task in metrics.BINARY:
            yield dict(base, analysis="binary", **metrics.binary(gold, usable))
        elif task == "conclusions":
            yield dict(base, analysis="generation", **metrics.generation(usable))
        else:
            yield dict(
                base,
                analysis="icd_categories" if task == "icd_codes" else "exact_name",
                **metrics.sets(task, gold, usable),
            )


def judge_statistics(labels, groups):
    recall_groups = {key: rows for key, rows in groups.items() if key[0] == RECALL}
    if recall_groups:
        usable = [
            {
                case
                for case, row in entries.items()
                if row["status"] != "invalid_forecast"
            }
            for entries in recall_groups.values()
        ]
        common = set.intersection(*usable)
        reference_lists = {}
        for (_, model, effort), entries in sorted(recall_groups.items()):
            for population, cohort in (
                ("eligible", labels.keys()),
                ("common_usable", common),
            ):
                counts = Counter()
                for case in cohort & entries.keys():
                    row = entries[case]
                    counts["forecasts"] += 1
                    if row["status"] == "invalid_forecast":
                        counts["invalid_forecasts"] += 1
                        continue
                    if row["status"] not in ("scored", "unresolved_judge"):
                        raise ValueError("Unexpected per-reference judge status.")
                    refs = row["reference_items"]
                    if reference_lists.setdefault(case, refs) != refs:
                        raise ValueError(f"Conflicting insight references for {case}.")
                    if row["status"] == "unresolved_judge":
                        counts["unresolved"] += 1
                        continue
                    flags = row["reference_flags"]
                    if len(flags) != len(refs) or any(
                        type(v) is not int or v not in (0, 1) for v in flags
                    ):
                        raise ValueError(f"Invalid per-reference flags for {case}.")
                    counts.update(
                        scored=1,
                        reference_count=len(refs),
                        recovered_references=sum(flags),
                        cases_with_match=int(any(flags)),
                        usable_empty_lists=int(not row["predicted_items"]),
                    )
                yield dict(
                    model=model,
                    effort=effort,
                    task="conclusions",
                    analysis=RECALL,
                    population=population,
                    planned=len(labels),
                    eligible=len(cohort),
                    missing=len(cohort) - counts["forecasts"],
                    **recall_metrics(counts),
                )
    eligible = len(labels)
    for (protocol, model, effort), entries in sorted(groups.items()):
        if protocol == RECALL:
            continue
        counts, scores = Counter(), Counter()
        for row in entries.values():
            status = row["status"]
            if status == "invalid_forecast":
                counts["invalid"] += 1
                continue
            if status not in {
                "scored",
                "unresolved_shortlist",
                "unresolved_pair_scores",
                "unresolved_judge",
            }:
                raise ValueError(f"Unknown judge status: {status}")
            if "predicted_items" in row:
                counts["usable_empty_lists"] += not row["predicted_items"]
            if protocol in {"diagnosis", "conclusions"} and "pair_scores" in row:
                counts["shortlisted_forecasts"] += 1
                counts["shortlisted_pairs"] += len(row["pair_scores"])
                counts["possible_pairs"] += len(row["predicted_items"]) * len(
                    row["reference_items"]
                )
                counts["no_shortlisted_pairs"] += not row["pair_scores"]
            if status != "scored":
                counts["unresolved"] += 1
                continue
            tp, fp, fn = (row[key] for key in ("tp", "fp", "fn"))
            counts.update(
                scored=1,
                tp=tp,
                fp=fp,
                fn=fn,
                exact=int(fp == fn == 0),
                matches=int(tp > 0),
            )
            scores.update(score for _, _, score in row.get("pair_scores", []))
        scored = counts["scored"]
        usable = len(entries) - counts["invalid"]
        output = dict(
            model=model,
            effort=effort,
            task="conclusions" if protocol == "conclusions" else "diagnosis_text",
            analysis=protocol,
            population="eligible",
            planned=eligible,
            eligible=eligible,
            saved=len(entries),
            usable=usable,
            invalid=counts["invalid"],
            missing=eligible - len(entries),
            coverage=metrics.divide(usable, eligible),
            scored=scored,
            unresolved=counts["unresolved"],
            judge_coverage=metrics.divide(scored, eligible),
            cases_with_match=counts["matches"],
            usable_empty_lists=counts["usable_empty_lists"],
            **metrics.overlap(
                counts["tp"],
                counts["fp"],
                counts["fn"],
                counts["exact"],
                scored,
                eligible,
            ),
        )
        if protocol in {"diagnosis", "conclusions"}:
            output.update(
                {
                    key: counts[key]
                    for key in (
                        "shortlisted_forecasts",
                        "shortlisted_pairs",
                        "possible_pairs",
                        "no_shortlisted_pairs",
                    )
                }
            )
            output.update(
                shortlisted_fraction=metrics.divide(
                    counts["shortlisted_pairs"], counts["possible_pairs"]
                ),
                **{f"pair_scores_{score}": scores[score] for score in range(1, 6)},
            )
        yield output


def write(root, records, provenance):
    root.mkdir(parents=True, exist_ok=True)
    columns = ["model", "effort", "task", "analysis", "population"]
    columns.extend(sorted({key for row in records for key in row} - set(columns)))
    target = root / "per_model.csv"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(target)
    save(root / "per_model.json", {"inputs": provenance, "per_model": records})
