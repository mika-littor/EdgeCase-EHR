"""Audit saved repeat judgments without submitting model requests."""

import argparse
import json
import math
from pathlib import Path


def agreement(rows):
    counts = {f"{old}_to_{new}": sum((r["saved"], r["repeat"]) == (old, new) for r in rows)
              for old in (0, 1) for new in (0, 1)}
    n = len(rows)
    fraction = (counts["0_to_0"] + counts["1_to_1"]) / n
    z = 1.959963984540054
    denominator = 1 + z**2 / n
    center = (fraction + z**2 / (2 * n)) / denominator
    margin = z * math.sqrt(fraction * (1 - fraction) / n + z**2 / (4 * n**2)) / denominator
    return {"decisions": n, **counts, "agreement": fraction, "agreement_wilson_95_ci": [center - margin, center + margin]}


def audit(path, per_stratum=200):
    groups = {name: [] for name in ("full", "first_5", "first_10")}
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for row in map(json.loads, stream):
            key = row["request_sha256"]
            if not key or key in seen or row["stratum"] not in groups:
                raise ValueError("Duplicate or invalid repeat request.")
            if any(type(row[k]) is not int or row[k] not in (0, 1) for k in ("saved", "repeat")):
                raise ValueError("Expected paired binary decisions.")
            seen.add(key)
            groups[row["stratum"]].append(row)
    if per_stratum < 1 or any(len(rows) != per_stratum for rows in groups.values()):
        raise ValueError(f"Expected {per_stratum} pairs in each of the three strata.")
    return dict(strata={k: agreement(v) for k, v in groups.items()},
                pooled_equal_strata=agreement([r for rows in groups.values() for r in rows]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decisions", type=Path)
    parser.add_argument("--per-stratum", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(audit(args.decisions, args.per_stratum), indent=2))
