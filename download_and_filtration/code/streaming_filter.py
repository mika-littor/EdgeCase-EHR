"""Submit metadata-eligible XMLs as they arrive, then reconcile the full cohort.

One coordinator owns all submissions. Per-shard manifests are immutable; PMCID
registration precedes submission and does not depend on model decisions.
"""
import argparse
import json
import os
import time
import traceback
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

import run_full_filtration as run
import package_final_dataset
import batch_recovery

ROOT = run.ROOT
STREAM = ROOT / 'streaming_batches'
TERMINAL = {'completed', 'failed', 'expired', 'cancelled'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def manifests():
    return [load(path) for path in sorted(STREAM.glob('part_*/manifest.json'))]


def ledger_snapshot():
    # The downloader appends concurrently. Ignore only an incomplete final line.
    latest = {}
    with (ROOT / 'data/download_ledger.jsonl').open('rb') as f:
        for line in f:
            if not line.endswith(b'\n'):
                break
            if line.strip():
                row = json.loads(line)
                latest[row['pmcid']] = row
    return latest


def write_status(stage, shards, **extra):
    submitted = sum(s['requests'] for s in shards if (ROOT / s['path']).parent.joinpath('submission.json').exists())
    valid, complete_parts, counts = 0, 0, Counter()
    retry_requests, recovery_pending, attention = 0, 0, []
    batches = []
    for shard in shards:
        folder = (ROOT / shard['path']).parent
        check = load(folder / 'validation.json') or {}
        valid += check.get('valid', 0)
        complete_parts += bool(check and not check.get('missing_or_invalid'))
        current = load(folder / 'status.json') or load(folder / 'submission.json')
        if current:
            batches.append({'part': folder.name, 'batch_id': current['id'], 'status': current['status'],
                            'requests': shard['requests'], 'request_counts': current.get('request_counts'),
                            'errors': current.get('errors')})
        local = load(folder / 'cleaning_statistics.json')
        if local:
            counts.update(local)
        recovery = load(folder / 'recovery_summary.json') or {}
        retry_requests += recovery.get('retry_requests_submitted', 0)
        recovery_pending += recovery.get('unresolved', 0)
        if check.get('requires_attention'):
            attention.append(folder.name)
    value = {'stage': stage, 'updated_at': run.now(), 'shards': len(shards),
             'registered_requests': sum(s['requests'] for s in shards), 'submitted_requests': submitted,
             'valid_responses': valid, 'completed_shards': complete_parts, 'filter_counts': dict(counts),
             'batches': batches, 'retry_requests_submitted': retry_requests,
             'recovery_requests_pending': recovery_pending, 'recovery_requires_attention': attention, **extra}
    run.save(ROOT / 'streaming_filter_status.json', value)
    lines = ['# Filtration while XML downloading', '', f'Status: **{stage}**. Updated UTC: {value["updated_at"]}.', '',
             '| Measure | Count |', '|---|---:|',
             f'| Frozen input records | {value["registered_requests"]} |',
             f'| Requests submitted | {submitted} |', f'| Valid responses collected | {valid} |',
             f'| Completed batches | {complete_parts} |']
    for name, count in sorted(counts.items()):
        lines.append(f'| {name} | {count} |')
    lines += ['', 'Inputs are selected using metadata/date checks only. Model outcomes do not affect further downloading or cohort inclusion.', '',
              '| Batch | Requests | Status | ID |', '|---|---:|---|---|']
    lines.extend(f'| {b["part"]} | {b["requests"]} | {b["status"]} | {b["batch_id"]} |' for b in batches)
    if extra.get('error'):
        lines += ['', 'Execution issue: ' + extra['error']]
    (ROOT / 'paper').mkdir(exist_ok=True)
    (ROOT / 'paper/streaming_filter_progress.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(value), flush=True)


def prepare_available(shards):
    registered = set()
    for shard in shards:
        if registered.intersection(shard['pmcids']):
            raise ValueError('PMCID registered in more than one request shard')
        registered.update(shard['pmcids'])
    latest = ledger_snapshot()
    available = [p for p, row in latest.items() if row['status'] == 'eligible_metadata_candidate' and p not in registered]
    available.sort(key=lambda p: int(p[3:]))
    # Send the initial available records immediately. Later arrivals accumulate
    # to the recorded size or time threshold. A completed download always flushes the tail.
    finished = load(ROOT / 'data/cohort_manifest.json') or {}
    if shards and available and not finished.get('complete'):
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(shards[-1]['prepared_at'])).total_seconds()
        if len(available) < run.CONFIG['streaming_min_requests'] and age < run.CONFIG['streaming_max_wait_seconds']:
            return shards
    prompt = (ROOT / 'prompts' / (run.VID + '.txt')).read_text(encoding='utf-8')
    buffer, inputs, provenance, byte_count = [], [], [], 0

    def flush():
        nonlocal buffer, inputs, provenance, byte_count
        if not buffer:
            return
        folder = STREAM / f'part_{len(shards) + 1:04d}'
        # A partially prepared folder without a manifest was never registered or submitted.
        if (folder / 'submission_attempt.json').exists() and not (folder / 'manifest.json').exists():
            raise ValueError('Submission exists without an input manifest')
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'requests.jsonl'
        path.write_bytes(b''.join(buffer))
        run.transport.write_jsonl(folder / 'inputs.jsonl', inputs)
        run.transport.write_jsonl(folder / 'provenance.jsonl', provenance)
        shard = {'path': str(path.relative_to(ROOT)), 'requests': len(buffer), 'bytes': byte_count,
                 'sha256': run.transport.sha(path.read_bytes()), 'pmcids': [r['pmcid'] for r in inputs],
                 'input_sha256': run.transport.sha((folder / 'inputs.jsonl').read_bytes()),
                 'prompt_sha256': run.transport.sha(prompt.encode()), 'version_id': run.VID,
                 'model': run.CONFIG['model'], 'prepared_at': run.now(),
                 'selection': 'All newly available metadata/date-passing records; independent of all model labels.'}
        run.save(folder / 'manifest.json', shard)
        shards.append(shard)
        buffer, inputs, provenance, byte_count = [], [], [], 0

    for pmcid in available:
        item = latest[pmcid]
        xml = ROOT / item['xml_path']
        if run.transport.sha(xml.read_bytes()) != item['xml_sha256']:
            raise ValueError('Changed source XML: ' + pmcid)
        is_case, case, error = run.transport.META['parse_case_report_xml'](str(xml))
        if error or not is_case or not case or case['pmcid'] != pmcid or not case['content'].strip():
            raise ValueError('Invalid source extraction: ' + pmcid)
        line = (json.dumps(run.request_for(case, prompt), ensure_ascii=False) + '\n').encode()
        if len(line) > run.CONFIG['batch_max_bytes']:
            raise ValueError('Single request exceeds file limit')
        if buffer and (len(buffer) >= run.CONFIG['batch_max_requests'] or byte_count + len(line) > run.CONFIG['batch_max_bytes']):
            flush()
        buffer.append(line)
        inputs.append(case)
        provenance.append(item)
        byte_count += len(line)
    flush()
    run.save(STREAM / 'registry.json', {'updated_at': run.now(), 'pmcids': sorted(registered | set(available)),
                                      'shards': [s['path'] for s in shards],
                                      'policy': 'One original request per PMCID; future finalization reuses these batches.'})
    return shards


def clean_shard(shard):
    folder = (ROOT / shard['path']).parent
    if run.transport.sha((folder / 'inputs.jsonl').read_bytes()) != shard['input_sha256']:
        raise ValueError('Frozen shard inputs changed')
    labels = {r['pmcid']: r for r in run.read_lines(folder / 'labels.jsonl')}
    filtered, removed, counts = [], [], Counter()
    for case in run.read_lines(folder / 'inputs.jsonl'):
        label = labels.get(case['pmcid'])
        if not label:
            continue
        counts['positive' if label['label'] else 'negative'] += 1
        if label['label']:
            cleaned = run.transport.CLEAN['clean_case_content'](case['content'])
            if cleaned:
                filtered.append({'pmcid': case['pmcid'], 'title': case['article_title'], 'content': cleaned})
                counts['retained_after_cleaning'] += 1
            else:
                removed.append(case)
                counts['removed_by_cleaning'] += 1
    run.transport.write_jsonl(folder / 'filtered_cases.jsonl', filtered)
    run.transport.write_jsonl(folder / 'removed_by_cleaning.jsonl', removed)
    run.save(folder / 'cleaning_statistics.json', dict(counts))


def tick(key):
    shards = prepare_available(manifests())
    write_status('submitting_and_collecting', shards)
    for shard in shards:
        folder = (ROOT / shard['path']).parent
        validation = load(folder / 'validation.json')
        if validation and not validation['missing_or_invalid']:
            continue
        if (folder / 'first_collection_validation.json').exists():
            batch_recovery.recover(shard, key)
            clean_shard(shard)
            write_status('filtering_with_targeted_recovery', shards)
            continue
        batch = run.submit_shard(shard, key)
        batch = run.transport.api('batches/' + batch['id'], key)
        run.save(folder / 'status.json', batch)
        write_status('filtering_while_downloading', shards)
        if batch['status'] in TERMINAL:
            run.collect_shard(shard, batch, key, allow_partial=True)
            if (load(folder / 'validation.json') or {}).get('missing_or_invalid'):
                batch_recovery.recover(shard, key)
            clean_shard(shard)
    write_status('filtering_while_downloading', shards)
    package_final_dataset.update_progress(ROOT)
    # Download completes independently; only finalize after its report writer exits.
    manifest = load(ROOT / 'data/cohort_manifest.json')
    if not manifest or not manifest.get('complete') or (ROOT / 'running.lock').exists():
        return False
    cohort = {r['pmcid']: r for r in run.read_lines(run.COHORT)}
    registered = {p for shard in shards for p in shard['pmcids']}
    if registered - set(cohort):
        raise ValueError('An early submitted PMCID is absent from the final metadata cohort')
    if set(cohort) != registered:
        return False  # A download completed during this tick; prepare the remaining records next time.
    labels = {}
    for shard in shards:
        folder = (ROOT / shard['path']).parent
        validation = load(folder / 'validation.json')
        if validation and validation.get('requires_attention'):
            raise RuntimeError(f'Targeted retries exhausted. Review {folder.name}/validation.json.')
        if not validation or validation['missing_or_invalid']:
            return False
        for case in run.read_lines(folder / 'inputs.jsonl'):
            if case != cohort[case['pmcid']]:
                raise ValueError('Early batch input differs from final cohort')
        for label in run.read_lines(folder / 'labels.jsonl'):
            if label['pmcid'] in labels:
                raise ValueError('Duplicate final label')
            labels[label['pmcid']] = label
    plan = {'version_id': run.VID, 'model': run.CONFIG['model'], 'requests': len(cohort), 'shards': shards,
            'cohort_sha256': manifest['cohort_sha256'], 'prompt_sha256': shards[0]['prompt_sha256'] if shards else None,
            'created_at': run.now(), 'submission_mode': 'Incremental while XML downloading; model decisions never affect cohort inclusion.'}
    run.save(ROOT / 'batches/plan.json', plan)
    run.finalize_labels(plan, labels)
    write_status('complete', shards)
    return True


def main():
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--key-file', type=Path)
    args = parser.parse_args()
    STREAM.mkdir(parents=True, exist_ok=True)
    lock = ROOT / 'streaming_filter.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('A streaming filtering coordinator already owns the lock')
    with os.fdopen(fd, 'w') as f:
        f.write(str(os.getpid()))
    try:
        key = run.transport.key_from_file(args.key_file) if args.key_file else os.getenv('OPENAI_API_KEY')
        cohort = load(ROOT / 'data/cohort_manifest.json') or {}
        empty = cohort.get('complete') and cohort.get('cohort_n') == 0
        if not key and not empty:
            raise ValueError('Set OPENAI_API_KEY or pass --key-file.')
        while True:
            complete = tick(key)
            if args.once or complete:
                return
            # New metadata arrivals are batched independently of all model labels.
            time.sleep(run.CONFIG['streaming_poll_seconds'])
    except Exception as e:
        write_status('stopped_with_error', manifests(), error=str(e))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
