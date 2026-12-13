"""Prepare and score list-length checks against saved per-reference judgments."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import random
import re
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from judges.pipeline.ledger import data_rows, item_list
from judges.pipeline.protocols import RECALL
from model_statistics.pipeline.inputs import case_id, check_file
from zero_shot.pipeline.common import load, save, write_rows

SEED = 20261208
RANDOM_ARMS = {
    "gpt-6-luna__none", "gpt-6.2-sol__medium", "gpt-6.2-sol__low", "gpt-6.1-sol__low",
    "claude-sonnet-5__medium", "claude-opus-4-7__off", "claude-sonnet-5__off",
    "gpt-6.1-terra__none", "claude-opus-4-8__medium", "claude-opus-4-8__off",
}


def arm_name(model, effort):
    if "/" in model:
        model = re.sub("[^a-z0-9]+", "_", model.lower())
    return model + "__" + effort


def subset(values, case, arm, variant):
    if variant == "random5" and len(values) > 5:
        rng = random.Random(f"20261212/{case}/{arm}")
        return tuple(values[i] for i in sorted(rng.sample(range(len(values)), 5)))
    return values[:10 if variant == "first10" else 5]


def read_judgments(path, gold, cache):
    if path.is_dir():
        folder = path / "results" if (path / "results").is_dir() else path
        report = load(folder / "metrics.json")
        if report["protocol"] != RECALL or not report["complete"]:
            raise ValueError("Expected a completed per-reference recall run.")
        path = folder / "forecasts_judged.jsonl"
        check_file(path, report["sha256"][path.name])
    groups = defaultdict(dict)
    seen = set()
    for row in data_rows(path):
        case = case_id(row)
        key = row["model"], row["effort"]
        if (case, key) in seen:
            raise ValueError("Repeated case and setting in judgment export.")
        seen.add((case, key))
        group = groups[key]
        if row["status"] == "invalid_forecast":
            continue
        if row["status"] != "scored":
            raise ValueError("Resolve pending judgments before computing recall.")
        refs = item_list(row["reference_items"])
        values = tuple(item_list(row["predicted_items"]))
        if not refs or gold.setdefault(case, refs) != refs:
            raise ValueError("References must be nonempty and consistent across settings.")
        flags = row["reference_flags"]
        if len(flags) != len(refs) or any(x not in (0, 1) for x in flags):
            raise ValueError("Expected one binary decision per reference.")
        if not values and any(flags):
            raise ValueError("Empty lists cannot recover references.")
        hits = sum(flags)
        if cache.setdefault((case, values), hits) != hits:
            raise ValueError("Identical candidate lists have conflicting scores.")
        group[case] = values
    return groups


def summarize(cases, refs, lengths, hits):
    n = len(cases)
    return dict(encounters=n, references=sum(refs), mean_length=mean(lengths),
                under_five=sum(x < 5 for x in lengths), exactly_five=lengths.count(5),
                at_most_five=sum(x <= 5 for x in lengths), over_ten=sum(x > 10 for x in lengths),
                micro_recall=sum(hits) / sum(refs),
                macro_recall=mean(h / r for h, r in zip(hits, refs, strict=True)))


def analyze(full, output, sample_size=500, variants=None, random_five=False, intervals=False,
            *, random_settings=None, sample_seed=SEED):
    gold, cache = {}, {}
    groups = read_judgments(full, gold, cache)
    if not groups or sample_size < 1:
        raise ValueError("Supply scored settings and a positive sample size.")
    common = sorted(set.intersection(*(set(g) for g in groups.values())))
    if sample_size > len(common):
        raise ValueError(f"Only {len(common)} cases have scored lists in every setting. Reduce --sample-size.")
    arms = {arm_name(*key) for key in groups}
    if len(arms) != len(groups):
        raise ValueError("Duplicate normalized model setting.")
    if random_settings is not None and set(random_settings) - arms:
        raise ValueError("Some random-five settings are absent from the full judgments.")
    selected_arms = RANDOM_ARMS if random_settings is None else set(random_settings)
    if (random_five or random_settings) and not arms & selected_arms:
        raise ValueError("No random-five settings match. Supply --random-five-settings.")
    sample = sorted(random.Random(sample_seed).sample(common, sample_size))
    save(output / "sample.json", {"seed": sample_seed, "encounter_ids": sample})
    rows, comparisons = [], []
    names = ["common", "sample", "first5", "first10"]
    if random_five or random_settings:
        names.append("random5")
    full_cache = cache
    for name in names:
        cache = full_cache.copy()
        cases = common if name == "common" else sample
        refs = [len(gold[c]) for c in cases]
        requested, matrix, missing = {}, {}, []
        for key, predictions in sorted(groups.items()):
            arm = arm_name(*key)
            if name == "random5" and arm not in selected_arms:
                continue
            selected = requested[arm] = {}
            for case in cases:
                values = predictions[case]
                if name not in ("common", "sample"):
                    values = subset(values, case, arm, name)
                selected[case] = values
                if (case, values) not in cache:
                    missing.append(dict(pmcid=case, model=key[0], effort=key[1], task="conclusions",
                                        valid_output=True, statements=list(values)))
        if not requested:
            raise ValueError("No matching settings for the requested comparison.")
        if name not in ("common", "sample"):
            write_rows(output / f"{name}.jsonl", iter(missing))
        if path := (variants or {}).get(name):
            expected = {(r["model"], r["effort"], r["pmcid"]): tuple(r["statements"]) for r in missing}
            supplied = read_judgments(path, gold, cache)
            actual = {(*k, c): v for k, arm in supplied.items() for c, v in arm.items()}
            if expected != actual:
                raise ValueError(f"{name} judgments differ from the requested lists.")
        if any((r["pmcid"], tuple(r["statements"])) not in cache for r in missing):
            rows.append(dict(variant=name, status="pending", lists_requested=len(missing)))
            continue
        for arm, selected in requested.items():
            lengths = [len(selected[c]) for c in cases]
            hits = matrix[arm] = [cache[c, selected[c]] for c in cases]
            rows.append(dict(variant=name, setting=arm, status="scored",
                             **summarize(cases, refs, lengths, hits)))
        if intervals and len(matrix) > 1 and name in ("common", "first5"):
            import numpy as np
            ranked = sorted(matrix, key=lambda k: (-sum(matrix[k]), k))
            pairs = list(combinations(range(len(ranked)), 2))
            results = bootstrap(np.array(refs), np.array([matrix[k] for k in ranked]).T, pairs)
            for metric, estimates in results.items():
                for (i, j), (diff, lo, hi, lower, upper) in zip(pairs, estimates, strict=True):
                    comparisons.append(dict(variant=name, metric=metric, setting=ranked[i],
                                            comparison=ranked[j], difference_pp=diff,
                                            paired_95_pp=[lo, hi], simultaneous_95_pp=[lower, upper]))
    save(output / "recall.json", dict(rows=rows, comparisons=comparisons))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--random-five", action="store_true")
    parser.add_argument("--random-five-settings", nargs="+", metavar="MODEL__EFFORT")
    parser.add_argument("--sample-seed", type=int, default=SEED)
    parser.add_argument("--bootstrap", action="store_true")
    for variant in ("first5", "first10", "random5"):
        parser.add_argument("--" + variant, type=Path)
    args = parser.parse_args()
    variants = {k: getattr(args, k) for k in ("first5", "first10", "random5")}
    rows = analyze(args.full, args.output_dir, args.sample_size, variants,
                   args.random_five or bool(args.random5), args.bootstrap,
                   random_settings=args.random_five_settings, sample_seed=args.sample_seed)
    print("Pending variants", [row["variant"] for row in rows if row["status"] == "pending"])


def bootstrap(refs, hits, pairs):
    import numpy as np
    rng = np.random.default_rng(SEED)
    draws = 50_000
    micro = np.empty((draws, hits.shape[1]))
    macro = np.empty_like(micro)
    encounter_recall = hits / refs[:, None]
    inputs = np.column_stack([refs, hits, encounter_recall])
    probabilities = np.full(len(refs), 1 / len(refs))
    for start in range(0, draws, 1000):
        weights = rng.multinomial(len(refs), probabilities, size=1000)
        totals = weights @ inputs
        micro[start:start + 1000] = 100 * totals[:, 1:1 + hits.shape[1]] / totals[:, :1]
        macro[start:start + 1000] = 100 * totals[:, 1 + hits.shape[1]:] / len(refs)
    rows = {}
    for name, estimates, scores in (
        ("micro", micro, 100 * hits.sum(axis=0) / refs.sum()),
        ("macro", macro, 100 * encounter_recall.mean(axis=0)),
    ):
        left, right = np.array(pairs).T
        differences = estimates[:, left] - estimates[:, right]
        center = scores[left] - scores[right]
        intervals = np.percentile(differences, [2.5, 97.5], axis=0).T
        se = differences.std(axis=0, ddof=1)
        standardized = (differences - center) / np.where(se > 0, se, 1)
        critical = np.percentile(np.abs(standardized).max(axis=1), 95)
        rows[name] = list(zip(center, intervals[:, 0], intervals[:, 1], center - critical * se, center + critical * se, strict=True))
    return rows


if __name__ == "__main__":
    main()
