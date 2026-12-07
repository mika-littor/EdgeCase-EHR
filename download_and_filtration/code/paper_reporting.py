"""Auditable corpus flow and reproducibility material; never reads API credentials."""
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def load(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def progress_report(root, config, progress):
    folder = root / 'paper'
    previous = load(folder / 'paper_statistics.json')
    previous.update({'run_id': root.name, 'updated_at_utc': progress['updated_at'],
                     'stage': progress['stage'], 'complete': progress['stage'] == 'complete',
                     'start_date': config['start_date'], 'end_date': config['end_date'],
                     'date_basis': config['date_basis'], 'license_group': config['license_group'],
                     'model_requested': config['model'], 'prompt_version': config['version_id'],
                     'reasoning_effort': config['reasoning_effort'], 'max_completion_tokens': 4096,
                     'sampling': 'None; exhaustive enumeration of the configured query.',
                     'reference_labels': 'Full-data outputs have no new independent reference annotations.'})
    for name in ['search_pool_n', 'processed', 'remaining', 'part', 'total_parts', 'batch_status', 'error']:
        if name in progress:
            previous[name] = progress[name]
    if progress['stage'] in {'downloading', 'download_complete'} and 'counts' in progress:
        previous['download_status_counts'] = progress['counts']
    manifest = load(root / 'data/cohort_manifest.json')
    if manifest.get('complete'):
        previous.update({'search_pool_n': manifest['search_pool_n'], 'processed': manifest['search_pool_n'],
                         'remaining': 0, 'download_status_counts': manifest['download_counts'],
                         'case_report_candidates_n': manifest['cohort_n'],
                         'xml_downloaded_and_verified_n': manifest.get('xml_downloaded_and_verified_n'),
                         'xml_files_stored_n': manifest.get('xml_files_stored_n'),
                         'cohort_sha256': manifest['cohort_sha256']})
    if 'filter_counts' in progress:
        previous['filter_counts'] = progress['filter_counts']
    plan = load(root / 'batches/plan.json')
    if plan:
        previous['model_requests_planned_n'] = plan['requests']
        previous['batch_shards_n'] = len(plan['shards'])
        valid, resolved_shards = 0, 0
        for shard in plan['shards']:
            validation = load((root / shard['path']).parent / 'validation.json')
            valid += validation.get('valid', 0)
            resolved_shards += bool(validation and not validation.get('missing_or_invalid'))
        previous['valid_model_responses_n'] = valid
        previous['resolved_batch_shards_n'] = resolved_shards
    final = load(folder / 'final_audit.json')
    if final:
        previous['filter_counts'] = final['filter_counts']
        previous['token_usage'] = final['token_usage']
        previous['failed_criterion_counts_nonexclusive'] = final['failed_criterion_counts_nonexclusive']
        previous['checks_passed'] = final['checks_passed']
        previous['batch_execution_accounting'] = final.get('batch_execution_accounting')
    if progress['stage'] != 'stopped_with_error':
        previous.pop('error', None)
    save(folder / 'paper_statistics.json', previous)
    values = [('Unique articles returned by the full query', previous.get('search_pool_n')),
              ('Articles processed for metadata/XML', previous.get('processed')),
              ('XMLs downloaded and verified', previous.get('xml_downloaded_and_verified_n')),
              ('Case reports passing metadata, date and extraction checks', previous.get('case_report_candidates_n')),
              ('Valid V4 model responses', previous.get('valid_model_responses_n'))]
    for key, label in [('positive', 'Accepted by V4 before cleaning'), ('negative', 'Rejected by V4'),
                       ('removed_by_cleaning', 'Accepted but removed by cleaning'),
                       ('retained_after_cleaning', 'Final retained clinical case reports')]:
        values.append((label, previous.get('filter_counts', {}).get(key)))
    lines = ['# Full-data XML and filtration: paper record', '',
             f"Status: **{previous['stage']}**. Updated UTC: {previous['updated_at_utc']}.",
             'Counts are provisional until status is `complete`.', '',
             '| Stage | Count |', '|---|---:|']
    for name, number in values:
        lines.append(f"| {name} | {number if number is not None else 'Pending'} |")
    lines += ['', '## Methods', '',
              f"PMC was queried for publications from {config['start_date']} through {config['end_date']}, "
              'inclusive, restricted to CC BY-NC, CC BY-NC-SA and CC BY-NC-ND licenses and excluding embargoed records. '
              'The complete query was recursively partitioned by date to avoid ESearch result limits. '
              'No sampling, title keyword, language, patient count or clinical eligibility prefilter was applied. '
              'Published open-access XMLs were retrieved using the official PMC AWS service or reused from a configured pilot cache. '
              'Exact XML article-type case-report and the earliest electronic/print publication interval were checked. '
              'Publication intervals crossing the configured boundaries and records lacking usable dates were excluded. '
              'Abstracts, body, table text and figure captions were extracted using the frozen pilot extractor.', '',
              f"Each candidate was assessed by {config['model']} using `{config['version_id']}`, "
              'reasoning effort `none`, maximum completion 4096 tokens, Chat Completions via the 24-hour Batch API. '
              'The four required criteria were English language, exactly one primary human patient, central case focus, '
              'and a detailed clinical narrative. Eligibility required all four criteria. '
              'The unchanged clinical-text cleaner was applied after model acceptance; full original text and raw model '
              'responses were preserved. Empty cleaning results were recorded separately. '
              'API failures and invalid responses are unresolved processing outcomes, not eligibility exclusions.', '',
              'The full-data outputs have not received new independent human or assistant reference labels. '
              'Corpus counts and acceptance rates must not be described as accuracy. '
              'This snapshot does not include later PMC deposits or later article updates.', '',
              '## Downloads and exclusions', '']
    if (root / 'streaming_batches/registry.json').exists():
        lines += ['Metadata/date-passing inputs '
                  'were frozen in disjoint PMCID shards and submitted incrementally. Downloads and candidate selection '
                  'proceeded independently of model decisions. Finalization reconciled each input '
                  'against the complete metadata-selected cohort and reused its existing response.', '',
                  'Concurrent-stage progress is saved in `streaming_filter_progress.md`.', '']
    if (root / 'data/checksum_recovery/verified_public_object_recovery_report.json').exists():
        lines += ['Integrity recovery: stale checksum values in PMC article JSON metadata were recorded separately. '
                  'Affected current XML objects were accepted only after conditional HTTPS retrieval from the official '
                  'PMC S3 bucket, exact equality between the server object ETag and independently computed MD5, '
                  'SHA-256 verification and exact PMCID verification. Original metadata was preserved; no clinical '
                  'eligibility criteria changed. See `../data/checksum_recovery/verified_public_object_recovery_report.json` '
                  'and per-article integrity recovery records. '
                  'Object checksum documentation: https://docs.aws.amazon.com/AmazonS3/latest/API/API_Object.html.', '']
    for name, number in sorted(previous.get('download_status_counts', {}).items()):
        lines.append(f'- {name}: {number}')
    if previous.get('error'):
        lines += ['', '## Unresolved execution issue', '', previous['error']]
    lines += ['', '## Reproducibility files', '',
              '- `../config.json`: date window, model, prompt version and run settings.',
              '- `../setup_verification.json`: frozen prompt/extractor/cleaner hashes.',
              '- `../data/search/`: raw query responses and exact query translations.',
              '- `../data/download_ledger.jsonl`: per-article provenance and exclusion status.',
              '- `article_download_decisions.csv`: download/metadata/date flow by PMCID.',
              '- `model_decisions.csv`: all final eligibility decisions and cleaning outcomes.',
              '- `publication_months.csv`: candidate and retained counts by earliest publication month.',
              '- `final_audit.json`: identities, reconciled counts, hashes, token usage and checks.',
              '- `paper_statistics.json`: machine-readable statistics.', '']
    (folder / 'paper_methods_and_flow.md').write_text('\n'.join(lines), encoding='utf-8')
    with (folder / 'cohort_flow.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['stage', 'count', 'complete'])
        writer.writerows((name, number, previous['complete']) for name, number in values)


def download_audit(root, by_id, pool):
    path = root / 'paper/article_download_decisions.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['pmcid', 'status', 'article_type', 'license_code', 'version',
              'earliest_publication_lower', 'earliest_publication_upper', 'xml_sha256', 'xml_path', 'xml_url', 'error']
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(by_id[p] for p in pool)


def read_lines(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def final_audit(root, config, plan, labels, counts):
    out = root / 'results' / config['version_id']
    candidates = {row['pmcid'] for row in read_lines(root / 'data/cohort_all.jsonl')}
    kept = {row['pmcid'] for row in read_lines(out / 'filtered_cases.jsonl')}
    removed = {row['pmcid'] for row in read_lines(out / 'removed_by_cleaning.jsonl')}
    positive = {p for p, row in labels.items() if row['label'] == 1}
    negative = set(labels) - positive
    assert candidates == set(labels), 'Cohort/label identities differ'
    assert len(candidates) == plan['requests']
    assert kept.isdisjoint(removed) and kept | removed == positive
    assert positive.isdisjoint(negative) and positive | negative == candidates
    assert counts['positive'] == len(positive) and counts['negative'] == len(negative)
    assert counts['retained_after_cleaning'] == len(kept) and counts['removed_by_cleaning'] == len(removed)
    failed, usage, models = Counter(), Counter(), Counter()
    for row in labels.values():
        failed.update(row['failed_criteria'])
        models[row.get('returned_model') or 'not_reported'] += 1
        tokens = row.get('usage') or {}
        for name in ['prompt_tokens', 'completion_tokens', 'total_tokens']:
            usage[name] += tokens.get(name, 0)
        usage['cached_prompt_tokens'] += (tokens.get('prompt_tokens_details') or {}).get('cached_tokens', 0)
    dates = {row['pmcid']: row for row in read_lines(root / 'data/cohort_provenance.jsonl')}
    months = Counter()
    folder = root / 'paper'
    with (folder / 'model_decisions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        fields = ['pmcid', 'label', 'english', 'one_primary_human_case', 'central_case_focus',
                  'detailed_clinical_narrative', 'failed_criteria', 'reasoning', 'final_outcome',
                  'earliest_publication_lower', 'earliest_publication_upper', 'returned_model']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for pmcid in sorted(candidates, key=lambda p: int(p[3:])):
            row, date_info = labels[pmcid], dates[pmcid]
            outcome = 'retained' if pmcid in kept else 'removed_by_cleaning' if pmcid in removed else 'model_rejected'
            month = date_info['earliest_publication_lower'][:7]
            months[(month, 'candidate')] += 1
            months[(month, outcome)] += 1
            writer.writerow({'pmcid': pmcid, 'label': row['label'], **row['criteria_verification'],
                             'failed_criteria': '|'.join(row['failed_criteria']), 'reasoning': row['reasoning'],
                             'final_outcome': outcome, 'returned_model': row.get('returned_model'),
                             'earliest_publication_lower': date_info['earliest_publication_lower'],
                             'earliest_publication_upper': date_info['earliest_publication_upper']})
    with (folder / 'publication_months.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['month', 'candidates', 'model_rejected', 'removed_by_cleaning', 'retained'])
        for month in sorted({key[0] for key in months}):
            writer.writerow([month] + [months[(month, name)] for name in ['candidate', 'model_rejected', 'removed_by_cleaning', 'retained']])
    hash_files = [root / 'config.json', root / 'data/cohort_all.jsonl', root / 'data/cohort_provenance.jsonl',
                  root / 'prompts' / (config['version_id'] + '.txt'), root / 'source_snapshot/filter_metadata.py',
                  root / 'source_snapshot/combine_filtered_cases.py', out / 'filtered_cases.jsonl',
                  out / 'combined_for_annotation.jsonl', out / 'removed_by_cleaning.jsonl']
    audit = {'complete': True, 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
             'checks_passed': True, 'candidate_n': len(candidates), 'filter_counts': dict(counts),
             'failed_criterion_counts_nonexclusive': dict(failed), 'token_usage': dict(usage),
             'models_returned': dict(models),
             'checks': ['candidate/label identity equality', 'label partition exhaustive and disjoint',
                        'positive labels partitioned exactly into retained and removed-by-cleaning',
                        'all final counts reconcile', 'output hashes recorded'],
             'sha256': {str(path.relative_to(root)): file_hash(path) for path in hash_files},
             'accuracy': None, 'note': 'Counts are pipeline outcomes, not independent accuracy estimates.'}
    batch_tokens, attempts, retry_attempts, reported_batches, submitted_batches, failed_attempts = Counter(), 0, 0, 0, 0, 0
    for receipt_path in (root / 'streaming_batches').rglob('submission.json'):
        receipt = load(receipt_path)
        status = load(receipt_path.parent / 'status.json') or receipt
        definition = load(receipt_path.parent / 'manifest.json')
        count = definition.get('requests', 0)
        submitted_batches += 1
        attempts += count
        retry_attempts += count if definition.get('parent_path') else 0
        failed_attempts += (status.get('request_counts') or {}).get('failed', 0)
        reported = status.get('usage')
        if reported:
            reported_batches += 1
            for name in ['input_tokens', 'output_tokens', 'total_tokens']:
                batch_tokens[name] += reported.get(name, 0)
            batch_tokens['cached_input_tokens'] += (reported.get('input_tokens_details') or {}).get('cached_tokens', 0)
    audit['batch_execution_accounting'] = {
        'submitted_batches': submitted_batches, 'batch_requests_submitted_including_retries': attempts,
        'targeted_retry_requests': retry_attempts, 'server_failed_request_attempts_including_recovered': failed_attempts,
        'batches_with_reported_usage': reported_batches, 'reported_batch_token_usage': dict(batch_tokens),
        'successful_label_token_usage': dict(usage),
        'note': 'Retried attempts are separate from unique dataset inputs. Batch token totals cover batches with available native usage.'}
    save(folder / 'final_audit.json', audit)
