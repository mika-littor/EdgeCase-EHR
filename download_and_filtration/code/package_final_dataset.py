"""Publish a separate usable dataset only after all filtration stages reconcile."""
import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from run_context import ROOT
DESTINATION = ROOT / 'dataset'


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else {}


def rows(path, live=False):
    if path.exists():
        with path.open('rb') as f:
            for line in f:
                if live and not line.endswith(b'\n'):
                    break
                if line.strip():
                    yield json.loads(line)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def current_statistics(root):
    config = load(root / 'config.json')
    status = load(root / 'status.json')
    filtration = load(root / 'streaming_filter_status.json')
    final_audit = load(root / 'paper/final_audit.json')
    latest = {r['pmcid']: r for r in rows(root / 'data/download_ledger.jsonl', live=True)}
    counts = Counter(r['status'] for r in latest.values())
    pool_n = status.get('search_pool_n') or load(root / 'data/cohort_manifest.json').get('search_pool_n')
    if pool_n is None and (root / 'data/search_pool.json').exists():
        pool_n = len(load(root / 'data/search_pool.json'))
    filter_counts = final_audit.get('filter_counts') or filtration.get('filter_counts', {})
    return {
        'updated_at_utc': now(), 'complete': False, 'publication_start': config['start_date'],
        'publication_end': config['end_date'], 'source_run': str(root),
        'search_records_n': pool_n, 'records_processed_n': len(latest),
        'records_unprocessed_n': pool_n - len(latest) if pool_n is not None else None,
        'downloaded_xmls_verified_n': sum('xml_sha256' in r for r in latest.values()),
        'download_stage_outcomes': dict(counts),
        'case_report_xml_article_type_n': sum(r.get('article_type') == 'case-report' for r in latest.values()),
        'metadata_date_extraction_pass_n': counts['eligible_metadata_candidate'],
        'unresolved_download_failures_n': counts['download_failed'],
        'public_s3_object_checksum_recoveries_n': sum('integrity_recovery' in r for r in latest.values()),
        'filter_requests_submitted_n': filtration.get('submitted_requests', 0),
        'filter_retry_requests_submitted_n': filtration.get('retry_requests_submitted', 0),
        'filter_recovery_requests_pending_n': filtration.get('recovery_requests_pending', 0),
        'filter_recovery_requires_attention': filtration.get('recovery_requires_attention', []),
        'collected_valid_filter_responses_n': filtration.get('valid_responses', 0),
        'collected_filter_counts': filter_counts,
        'final_usable_case_reports_n': None,
        'note': 'Provisional until every download, response, cleaning and identity/count/hash check is complete. '
                'Downloaded XML count includes verified non-case-report XMLs. No accuracy is inferred from retention counts.'}


def write_report(destination, statistics):
    destination.mkdir(parents=True, exist_ok=True)
    is_final = statistics['complete']
    save(destination / ('filtration_statistics.json' if is_final else 'progress.json'), statistics)
    measures = [
        ('Unique records in the PMC query', statistics['search_records_n']),
        ('Records processed', statistics['records_processed_n']),
        ('Records still unprocessed', statistics['records_unprocessed_n']),
        ('XMLs downloaded and verified', statistics['downloaded_xmls_verified_n']),
        ('XMLs with case-report article type before date/extraction checks', statistics['case_report_xml_article_type_n']),
        ('Unresolved download failures', statistics['unresolved_download_failures_n'])]
    measures.append(('Recovered using verified current public S3 object checksum', statistics.get('public_s3_object_checksum_recoveries_n', 0)))
    measures.extend(('Download outcome: ' + name, count) for name, count in sorted(statistics['download_stage_outcomes'].items()))
    measures += [('Passed metadata, publication-date and text extraction checks', statistics['metadata_date_extraction_pass_n']),
                 ('Filter requests submitted', statistics['filter_requests_submitted_n']),
                 ('Additional targeted retry requests submitted', statistics.get('filter_retry_requests_submitted_n', 0)),
                 ('Requests still pending targeted recovery', statistics.get('filter_recovery_requests_pending_n', 0)),
                 ('Valid filter responses collected', statistics['collected_valid_filter_responses_n'])]
    fcounts = statistics['collected_filter_counts']
    for name, label in [('positive', 'Accepted by V4 before cleaning'), ('negative', 'Rejected by V4'),
                        ('removed_by_cleaning', 'Accepted but removed by clinical cleaning'),
                        ('retained_after_cleaning', 'Retained after clinical cleaning')]:
        measures.append((label, fcounts.get(name, 0) if is_final else fcounts.get(name)))
    measures.append(('FINAL USABLE CASE REPORTS', statistics['final_usable_case_reports_n']))
    stem = 'filtration_statistics' if is_final else 'progress'
    with (destination / (stem + '.csv')).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['stage', 'count', 'complete'])
        writer.writerows((name, value, is_final) for name, value in measures)
    lines = ['# Filtration dataset and stage counts', '',
             '**Complete and audited.**' if is_final else '**Still running: all counts below are provisional.**', '',
             f"Publication window: {statistics['publication_start']} through {statistics['publication_end']} inclusive.",
             f"Updated UTC: {statistics['updated_at_utc']}.", '', '| Stage | Count |', '|---|---:|']
    lines.extend(f"| {name} | {value if value is not None else 'Pending'} |" for name, value in measures)
    lines += ['', 'The ready-to-use primary dataset will be `case_reports.jsonl`, with `case_reports.csv` as a tabular copy. '
              'Each record contains PMCID, title and cleaned clinical case content. '
              '`case_report_metadata.jsonl` preserves source XML hashes, publication dates, licenses and model decisions. '
              '`dataset_manifest.json` is written last and confirms complete, reconciled outputs with hashes. '
              'Do not treat a provisional retained count as the final dataset size.', '',
              'Stage statistics describe pipeline outcomes, not human gold-standard accuracy. '
              'Per-article decisions and detailed methods remain in the source run paper folder.', '']
    (destination / ('filtration_report.md' if is_final else 'README.md')).write_text('\n'.join(lines), encoding='utf-8')


def update_progress(root=ROOT, destination=DESTINATION):
    if load(destination / 'dataset_manifest.json').get('complete'):
        finalize(root, destination)  # Recheck the immutable package before updating its progress aliases.
        statistics = load(destination / 'filtration_statistics.json')
        save(destination / 'progress.json', statistics)
        shutil.copyfile(destination / 'filtration_statistics.csv', destination / 'progress.csv')
        return statistics
    statistics = current_statistics(root)
    write_report(destination, statistics)
    return statistics


def finalize(root=ROOT, destination=DESTINATION):
    config = load(root / 'config.json')
    source = root / 'results' / config['version_id']
    manifest_path = destination / 'dataset_manifest.json'
    old = load(manifest_path)
    if old.get('complete'):
        if old['source_case_reports_sha256'] != digest(source / 'filtered_cases.jsonl'):
            raise ValueError('A different final dataset already exists; use a new versioned output folder.')
        for relative, expected in old['sha256'].items():
            if digest(destination / relative) != expected:
                raise ValueError('Published dataset artifact changed: ' + relative)
        return old
    download = load(root / 'data/cohort_manifest.json')
    audit = load(root / 'paper/final_audit.json')
    if not download.get('complete') or not audit.get('complete') or not audit.get('checks_passed'):
        raise ValueError('All download and filtration audits must pass before final dataset publication.')
    if (root / 'running.lock').exists():
        raise ValueError('Download worker still active; no final dataset published.')
    statistics = current_statistics(root)
    if statistics['records_unprocessed_n'] != 0 or statistics['unresolved_download_failures_n'] != 0:
        raise ValueError('Unprocessed records or unresolved downloads remain; final dataset withheld.')
    pool = set(load(root / 'data/search_pool.json'))
    ledger = {r['pmcid']: r for r in rows(root / 'data/download_ledger.jsonl')}
    assert set(ledger) == pool, 'Search/download identities do not reconcile'
    eligible = {p for p, r in ledger.items() if r['status'] == 'eligible_metadata_candidate'}
    cohort = {r['pmcid'] for r in rows(root / 'data/cohort_all.jsonl')}
    assert cohort == eligible, 'Eligible metadata/cohort identities do not reconcile'
    for relative, expected in audit['sha256'].items():
        if digest(root / relative) != expected:
            raise ValueError('Source audit hash mismatch: ' + relative)
    setup = load(root / 'setup_verification.json')
    for relative, expected in setup['source_hashes'].items():
        assert digest(root / relative) == expected, 'Frozen prompt or extraction/cleaning source changed'
    combined_records = list(rows(source / 'combined_for_annotation.jsonl'))
    combined = {r['pmcid']: r for r in combined_records}
    assert len(combined) == len(combined_records), 'Duplicate candidate response rows'
    assert set(combined) == cohort and all(type(r.get('label')) is int and r['label'] in {0, 1} for r in combined.values())
    kept_records = list(rows(source / 'filtered_cases.jsonl'))
    kept = {r['pmcid'] for r in kept_records}
    removed_records = list(rows(source / 'removed_by_cleaning.jsonl'))
    removed = {r['pmcid'] for r in removed_records}
    positive = {p for p, r in combined.items() if r['label'] == 1}
    negative = set(combined) - positive
    assert len(kept) == len(kept_records) and len(removed) == len(removed_records), 'Duplicate final records'
    assert kept.isdisjoint(removed) and kept | removed == positive
    assert all(r.get('content', '').strip() for r in kept_records), 'Empty retained clinical content'
    assert audit['candidate_n'] == len(cohort)
    assert audit['filter_counts'].get('retained_after_cleaning', 0) == len(kept)
    provenance = {r['pmcid']: r for r in rows(root / 'data/cohort_provenance.jsonl')}
    assert set(provenance) == cohort
    destination.mkdir(parents=True, exist_ok=True)
    canonical = destination / 'case_reports.jsonl'
    shutil.copyfile(source / 'filtered_cases.jsonl', canonical)
    with (destination / 'case_reports.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['pmcid', 'title', 'content'])
        writer.writeheader()
        writer.writerows(kept_records)
    with (destination / 'case_report_metadata.jsonl').open('w', encoding='utf-8') as f:
        for pmcid in sorted(kept, key=lambda p: int(p[3:])):
            decision = combined[pmcid]
            record = {**provenance[pmcid], 'prompt_version': config['version_id'],
                      'model_requested': config['model'], 'returned_model': decision.get('returned_model'),
                      'label': decision['label'], 'criteria_verification': decision['criteria_verification'],
                      'criteria_evidence': decision.get('criteria_evidence'), 'reasoning': decision.get('reasoning')}
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    statistics.update(complete=True, updated_at_utc=now(), final_usable_case_reports_n=len(kept),
                      filter_requests_submitted_n=len(cohort), collected_valid_filter_responses_n=len(combined),
                      collected_filter_counts={'positive': len(positive), 'negative': len(negative),
                                               'removed_by_cleaning': len(removed), 'retained_after_cleaning': len(kept)})
    write_report(destination, statistics)
    checks = {'complete': True, 'checked_at_utc': now(), 'checks_passed': True,
              'counts': {'search': len(pool), 'metadata_candidates': len(cohort), 'valid_labels': len(combined),
                         'positive': len(positive), 'negative': len(negative),
                         'removed_by_cleaning': len(removed), 'final_usable_case_reports': len(kept)},
              'checks': ['all search IDs processed', 'no unresolved downloads', 'eligible metadata equals full cohort',
                         'all source audit hashes match', 'frozen prompt/extractor/cleaner unchanged',
                         'one binary label for each candidate', 'positive records partition into retained and cleaning removals',
                         'no duplicate or empty retained case reports', 'dataset and provenance counts reconcile']}
    save(destination / 'completion_audit.json', checks)
    assert digest(canonical) == digest(source / 'filtered_cases.jsonl'), 'Canonical dataset copy differs'
    with (destination / 'case_reports.csv').open(newline='', encoding='utf-8-sig') as f:
        assert {r['pmcid'] for r in csv.DictReader(f)} == kept, 'CSV/JSONL identities differ'
    assert {r['pmcid'] for r in rows(destination / 'case_report_metadata.jsonl')} == kept
    final_names = ['case_reports.jsonl', 'case_reports.csv', 'case_report_metadata.jsonl',
                   'filtration_statistics.json', 'filtration_statistics.csv', 'filtration_report.md', 'completion_audit.json']
    result = {'complete': True, 'created_at_utc': now(), 'source_run': str(root), 'records': len(kept),
              'source_case_reports_sha256': digest(source / 'filtered_cases.jsonl'),
              'primary_dataset': 'case_reports.jsonl', 'publication_start': config['start_date'],
              'publication_end': config['end_date'], 'sha256': {name: digest(destination / name) for name in final_names}}
    save(manifest_path, result)  # The complete marker is always written last.
    (destination / 'README.md').write_text('Final dataset is complete and audited. See `filtration_report.md`, '
                                        '`filtration_statistics.json`, and `dataset_manifest.json`.\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--finalize', action='store_true')
    args = parser.parse_args()
    result = finalize() if args.finalize else update_progress()
    print(json.dumps(result, ensure_ascii=False, indent=2))

