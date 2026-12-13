"""Aggregate the private run without exporting case identifiers or note text."""

import argparse
from collections import Counter
import json
from math import sqrt
from pathlib import Path
import sqlite3
from statistics import mean, median

from prepare import SCALARS


def proportion(x, n):
    return x / n if n else None


def wilson(x, n):
    p = proportion(x, n)
    if p is None:
        return None
    z = 1.959963984540054
    center = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    margin = z * sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return [max(0, center - margin), min(1, center + margin)]


def binary_metrics(pairs):
    matrix = Counter(pairs)
    tp, fp, tn, fn = (matrix[k] for k in ((1, 1), (0, 1), (0, 0), (1, 0)))
    n = tp + fp + tn + fn
    return dict(valid=n, tp=tp, fp=fp, tn=tn, fn=fn, accuracy=proportion(tp + tn, n),
                sensitivity=proportion(tp, tp + fn), sensitivity_ci=wilson(tp, tp + fn),
                specificity=proportion(tn, tn + fp), specificity_ci=wilson(tn, tn + fp),
                precision=proportion(tp, tp + fp), f1=proportion(2 * tp, 2 * tp + fp + fn))


def binary(cases, results, task, ref_key=None):
    ref_key = ref_key or task
    predictions = [(r['references'][ref_key], results.get((r['id'], task), {}).get('label')) for r in cases]
    cross = Counter(predictions)
    categories = ('missing', '0', '1') if task in ('mortality', 'surgery') else ('missing', '-1', '0', '1')
    reference_table = {str(ref): {('missing' if pred is None else str(pred)): cross[ref, pred] for pred in
                                 (None, 0, 1, -1) if ('missing' if pred is None else str(pred)) in categories}
                       for ref in (0, 1)}
    report = dict(expected=len(cases), missing=sum(p is None for _, p in predictions),
                  reference_positive=sum(ref for ref, _ in predictions), reference_by_label=reference_table,
                  recognition=binary_metrics((ref, int(pred != 0)) for ref, pred in predictions if pred is not None))
    if task not in ('mortality', 'surgery'):
        report['excluded_by_hpi_label'] = sum(pred == -1 for _, pred in predictions)
    return report


def pod(cases, results):
    labels = [(r['references']['pod'], results.get((r['id'], 'pod'), {}).get('label')) for r in cases]
    errors = [p - g for g, p in labels if p is not None and p >= 0]
    n = len(errors)
    exact = errors.count(0)
    return dict(expected=len(labels), numeric=n, unknown=sum(p == -1 for _, p in labels),
                missing=sum(p is None for _, p in labels), exact=exact, exact_rate=proportion(exact, n),
                exact_rate_ci=wilson(exact, n), exact_over_expected=proportion(exact, len(labels)),
                within_one=sum(abs(e) <= 1 for e in errors), mae=mean(map(abs, errors)) if n else None,
                median_absolute_error=median(map(abs, errors)) if n else None,
                mean_error=mean(errors) if n else None)


def set_metrics(pairs):
    tp = sum(len(predicted & gold) for predicted, gold in pairs)
    fp = sum(len(predicted - gold) for predicted, gold in pairs)
    fn = sum(len(gold - predicted) for predicted, gold in pairs)
    return dict(admissions=len(pairs), tp=tp, fp=fp, fn=fn,
                precision=proportion(tp, tp + fp), recall=proportion(tp, tp + fn),
                f1=proportion(2 * tp, 2 * tp + fp + fn),
                exact_sets=sum(predicted == gold for predicted, gold in pairs))


def coding(cases, results):
    complete, all_cases = [], []
    observed = Counter()
    for row in cases:
        gold = set(row['codes'])
        cases_results = [results.get((row['id'], str(n)), {}) for n in range(1, len(row['entries']) + 1)]
        observed['entries'] += len(cases_results)
        good = [value for value in cases_results if value.get('codes')]
        observed['valid_entries'] += len(good)
        observed['entries_with_recorded_result'] += sum(bool(value) for value in cases_results)
        observed['context_entries'] += sum(value['context'] for value in good)
        observed['valid_entries_with_thinking'] += sum(bool(value['thinking_turns']) for value in good)
        predicted = {code for value in good for code in value['codes']}
        all_cases.append((predicted, gold))
        if len(good) == len(cases_results):
            complete.append((predicted, gold))
        gold_category = {code[:3] for code in gold}
        for value in good:
            observed['entry_any_exact_billed_match'] += bool(set(value['codes']) & gold)
            observed['entry_any_category_billed_match'] += bool({c[:3] for c in value['codes']} & gold_category)
    report = dict(expected_admissions=len(cases), completely_coded_admissions=len(complete), counts=dict(observed))
    for name, transform in (('code', lambda c: c), ('category', lambda c: c[:3])):
        report[name] = {}
        for subset, pairs in (('fully_coded', complete), ('all_sampled', all_cases)):
            report[name][subset] = set_metrics([({transform(c) for c in p}, {transform(c) for c in g})
                                                for p, g in pairs])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    private = parser.parse_args().directory
    with (private / 'cases.jsonl').open(encoding='utf-8') as handle:
        cases = list(map(json.loads, handle))
    main_cases = [r for r in cases if r['main']]
    pod_cases = [r for r in cases if r['pod']]
    icd_cases = [r for r in cases if r['entries']]
    expected = {
        'scalar': {(r['id'], t) for r in main_cases for t in SCALARS} | {(r['id'], 'pod') for r in pod_cases},
        'icd': {(r['id'], str(n)) for r in icd_cases for n in range(1, len(r['entries']) + 1)},
    }
    results = {'scalar': {}, 'icd': {}}
    for file in sorted(private.glob('shard-*.sqlite')):
        with sqlite3.connect(f'{file.resolve().as_uri()}?mode=ro', uri=True, timeout=20) as db:
            for stage, key, value in db.execute('select stage,key,value from result'):
                index = tuple(key.split(':'))
                assert index in expected[stage] and index not in results[stage]
                results[stage][index] = json.loads(value)
    scalars = results['scalar']
    aof = dict(scalars)
    for row in main_cases:
        labels = [scalars.get((row['id'], t), {}).get('label') for t in ('ahf', 'ali', 'aki', 'alf')]
        if None not in labels:
            aof[row['id'], 'any_aof'] = {'label': 1 if 1 in labels else -1 if -1 in labels else 0}
    report = dict(cohort=json.loads((private / 'cohort_summary.json').read_text()),
                  requests_expected={t: len(e) for t, e in expected.items()},
                  results_recorded={t: len(r) for t, r in results.items()},
                  scalar_thinking_observed=sum(value['thinking'] for value in scalars.values()),
                  binary={t: binary(main_cases, scalars, t) for t in SCALARS},
                  pod=pod(pod_cases, scalars), icd=coding(icd_cases, results['icd']))
    report['binary']['surgery_substantive_entry'] = report['binary']['surgery']
    report['binary']['surgery'] = binary(main_cases, scalars, 'surgery', 'surgery_literal')
    report['binary']['any_aof'] = binary(main_cases, aof, 'any_aof')
    report['complete'] = report['results_recorded'] == report['requests_expected']
    report['missing_requests'] = {stage: len(keys.difference(results[stage])) for stage, keys in expected.items()}
    (private / 'summary.tmp').write_text(json.dumps(report, indent=2) + '\n')
    (private / 'summary.tmp').replace(private / 'summary.json')
    print(json.dumps(dict(expected=report['requests_expected'], recorded=report['results_recorded'])), flush=True)


if __name__ == '__main__':
    main()
