"""Compare blinded review CSVs with separately held reference labels."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def summarize(pairs, total):
    n = len(pairs)
    matches = sum(a == b for a, b in pairs)
    left = sum(a for a, _ in pairs)
    right = sum(b for _, b in pairs)
    chance = left * right + (n - left) * (n - right)
    return dict(expected=total, paired=n, matching=matches,
                agreement=matches / n if n else None,
                cohen_kappa=(matches * n - chance) / (n * n - chance) if chance != n * n else None)


def bit(value):
    if value not in ("0", "1"):
        raise ValueError("Expected a binary score.")
    return int(value)


def keyed(path, protocol):
    items = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if protocol == "judge":
                kind, number = "judge", int(row["gold_index"])
            elif row["row_type"] == "case":
                kind, number = "case", None
            elif row["row_type"] == "statement":
                kind, number = "statement", int(row["statement_number"])
                if number < 1 or int(row["statement_index"]) != number - 1:
                    raise ValueError("Statement index and number disagree.")
            else:
                raise ValueError("Unknown extraction review row type.")
            key = row["cohort_id"], row["pmcid"], int(row["case_number"]), kind, number
            if not key[0] or not key[1] or key in items:
                raise ValueError("Missing or duplicate review identity.")
            items[key] = row
    if len({k[0] for k in items}) != 1:
        raise ValueError("Supply one nonempty review cohort at a time.")
    return items


def compare(protocol, reference, review):
    expected, observed = keyed(reference, protocol), keyed(review, protocol)
    if expected.keys() != observed.keys():
        raise ValueError("Use matching complete exports, including unanswered rows.")
    totals, pairs = defaultdict(int), defaultdict(list)
    for key, ref in expected.items():
        kind = key[3]
        if kind == "judge":
            scores = dict(judge=bit(ref["judge_score"]), reference=bit(ref["reference_score"]))
            if bit(ref["student_adjudicated"]):
                scores["recorded_adjudications"] = scores["reference"]
            field = "doctor_score"
        else:
            field = "statement_present" if kind == "statement" else "missing_idea"
            scores = {field: bit(ref[field])}
        for name, value in scores.items():
            totals[name] += 1
            answer = observed[key][field]
            if answer != "":
                pairs[name].append((value, bit(answer)))
    return {name: summarize(pairs[name], n) for name, n in totals.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=["judge", "extraction"])
    parser.add_argument("reference", type=Path)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.protocol, args.reference, args.review), indent=2))
