"""Evaluate resolved pairs with maximum one-to-one matching."""

import json
from collections import Counter, defaultdict
from functools import lru_cache

from zero_shot.pipeline.common import now, save, sha, write_rows

from .ledger import meta
from .protocols import RECALL

THRESHOLD = 4


def maximum_matching(n_pred, n_ref, edges):
    """Return deterministic maximum-cardinality indexed matches."""
    neighbors = [set() for _ in range(n_pred)]
    for i, j in edges:
        if not (0 <= i < n_pred and 0 <= j < n_ref):
            raise ValueError("Match edge falls outside the input lists.")
        neighbors[i].add(j)
    neighbors = [sorted(values) for values in neighbors]
    right = {}

    def augment(i, seen):
        for j in neighbors[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in right or augment(right[j], seen):
                right[j] = i
                return True
        return False

    for i in range(n_pred):
        augment(i, set())
    return sorted((i, j) for j, i in right.items())


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(counts):
    keys = (
        "forecasts",
        "scored",
        "invalid_forecasts",
        "unresolved",
        "tp",
        "fp",
        "fn",
        "exact_sets",
    )
    values = {key: counts[key] for key in keys}
    tp, fp, fn = values["tp"], values["fp"], values["fn"]
    return {
        **values,
        "coverage": divide(counts["scored"], counts["forecasts"]),
        "micro_precision": divide(tp, tp + fp),
        "micro_recall": divide(tp, tp + fn),
        "micro_f1": divide(2 * tp, 2 * tp + fp + fn),
        "exact_set_accuracy": divide(counts["exact_sets"], counts["scored"]),
    }


def recall_metrics(counts):
    return {
        **{
            key: counts[key]
            for key in (
                "forecasts",
                "scored",
                "invalid_forecasts",
                "unresolved",
                "recovered_references",
                "reference_count",
                "cases_with_match",
                "usable_empty_lists",
            )
        },
        "micro_recall": divide(
            counts["recovered_references"], counts["reference_count"]
        ),
        "any_match_rate": divide(counts["cases_with_match"], counts["scored"]),
    }


def publish(db, root, judges, complete):
    settings = defaultdict(Counter)
    joins = """
        SELECT f.*, r.items, j.result, j.failure AS judge_failure
          FROM forecasts f JOIN reference r USING(pmcid)
          LEFT JOIN jobs j ON j.stage=1 AND j.id=f.job
         ORDER BY f.model,f.effort,f.pmcid
    """

    @lru_cache(maxsize=16_384)
    def get_score(pair):
        row = db.execute(
            "SELECT result FROM jobs WHERE stage=2 AND id=?", (pair,)
        ).fetchone()
        return json.loads(row[0]) if row and row[0] is not None else None

    def records():
        for row in db.execute(joins):
            identity = {key: row[key] for key in ("id", "pmcid", "model", "effort")}
            totals = settings[row["model"], row["effort"]]
            totals["forecasts"] += 1
            if row["failure"] is not None:
                totals["invalid_forecasts"] += 1
                yield dict(identity, status="invalid_forecast", failure=row["failure"])
                continue
            candidate, gold = json.loads(row["predicted"]), json.loads(row["items"])
            identity.update(predicted_items=candidate, reference_items=gold)
            n_pred, n_ref = len(candidate), len(gold)
            if judges.name == RECALL:
                flags = [0] * n_ref
                if candidate:
                    flags = [
                        json.loads(value) if value is not None else None
                        for (value,) in db.execute(
                            """SELECT j.result FROM recall_items i
                                    JOIN jobs j ON j.stage=1 AND j.id=i.job
                                    WHERE i.forecast=? ORDER BY i.position""",
                            (row["id"],),
                        )
                    ]
                    if len(flags) != n_ref:
                        raise ValueError("Missing forecast-to-reference association.")
                if None in flags:
                    totals["unresolved"] += 1
                    yield dict(
                        identity, status="unresolved_judge", reference_flags=flags
                    )
                    continue
                hits = sum(flags)
                totals.update(
                    scored=1,
                    recovered_references=hits,
                    reference_count=n_ref,
                    usable_empty_lists=int(not candidate),
                    cases_with_match=int(hits > 0),
                )
                yield dict(
                    identity,
                    status="scored",
                    reference_flags=flags,
                    recovered_references=hits,
                    reference_count=n_ref,
                )
                continue
            grades, matching, n_matches = [], [], 0
            flags = {}
            if row["job"] is not None:
                if row["result"] is None:
                    totals["unresolved"] += 1
                    yield dict(
                        identity,
                        status=(
                            "unresolved_shortlist"
                            if judges.two_stage
                            else "unresolved_judge"
                        ),
                        failure=row["judge_failure"],
                    )
                    continue
                parsed = json.loads(row["result"])
                if judges.two_stage:
                    pending = []
                    for a, b in parsed:
                        pair = judges.pair_key(row["pmcid"], candidate[a], gold[b])
                        score = get_score(pair)
                        if score is None:
                            pending.append(pair)
                        grades.append([a, b, score])
                    if pending:
                        totals["unresolved"] += 1
                        yield dict(
                            identity,
                            status="unresolved_pair_scores",
                            missing_pair_keys=pending,
                            pair_scores=grades,
                        )
                        continue
                    matching = maximum_matching(
                        n_pred,
                        n_ref,
                        ((a, b) for a, b, grade in grades if grade >= THRESHOLD),
                    )
                    n_matches = len(matching)
                elif judges.name == "diagnosis-text-only":
                    matching = [
                        (pair["prediction_index"], pair["reference_index"])
                        for pair in parsed
                    ]
                    grades = [
                        [
                            pair["prediction_index"],
                            pair["reference_index"],
                            pair["score"],
                        ]
                        for pair in parsed
                    ]
                    n_matches = len(matching)
                else:
                    n_matches = sum(parsed["predicted_matches"])
                    flags = parsed
            tp, fp, fn = n_matches, n_pred - n_matches, n_ref - n_matches
            totals.update(scored=1, tp=tp, fp=fp, fn=fn, exact_sets=int(fp == fn == 0))
            yield dict(
                identity,
                status="scored",
                predicted_count=n_pred,
                reference_count=n_ref,
                tp=tp,
                fp=fp,
                fn=fn,
                pair_scores=grades,
                matches=matching if judges.name != "diagnosis-original" else None,
                **flags,
            )

    dest = root / "results"
    write_rows(dest / "forecasts_judged.jsonl", records())
    pair_rows = db.execute(
        "SELECT id,payload,result,failure,attempts FROM jobs WHERE stage=2 ORDER BY id"
    )
    write_rows(
        dest / "pair_scores.jsonl",
        (
            dict(
                pair_id=key,
                pmcid=entry[0],
                candidate=entry[1],
                reference=entry[2],
                score=json.loads(result) if result is not None else None,
                failure=failure,
                attempts=attempts,
            )
            for key, payload, result, failure, attempts in pair_rows
            for entry in [json.loads(payload)]
        ),
    )
    summarize = recall_metrics if judges.name == RECALL else metrics
    summary = {
        "protocol": judges.name,
        "complete": complete,
        "updated_at": now(),
        "acceptance_threshold": (
            THRESHOLD
            if judges.two_stage or judges.name == "diagnosis-text-only"
            else None
        ),
        "per_setting": [
            dict(model=model, effort=effort, **summarize(counts))
            for (model, effort), counts in sorted(settings.items())
        ],
        "total": summarize(sum(settings.values(), Counter())),
        "input_hashes": meta(db, "config"),
        "sha256": {
            name: sha(dest / name)
            for name in ("forecasts_judged.jsonl", "pair_scores.jsonl")
        },
    }
    save(dest / "metrics.json", summary)
    return summary
