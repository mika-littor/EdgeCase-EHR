"""Recover only missing/invalid responses; never resend an existing valid label."""
import json
import shutil
import run_full_filtration as run

TERMINAL = {'completed', 'failed', 'expired', 'cancelled'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def recover(shard, key):
    folder = (run.ROOT / shard['path']).parent
    first_labels, first_validation = folder / 'first_collection_labels.jsonl', folder / 'first_collection_validation.json'
    if not first_labels.exists():
        shutil.copyfile(folder / 'labels.jsonl', first_labels)
        shutil.copyfile(folder / 'validation.json', first_validation)
    requests = list(run.read_lines(run.ROOT / shard['path']))
    expected = {r['custom_id'] for r in requests}
    assert len(expected) == shard['requests']
    labels = {r['pmcid']: r for r in run.read_lines(first_labels)}
    active = False
    children = []
    for path in sorted(folder.glob('recovery_*/manifest.json')):
        child = load(path)
        children.append(child)
        child_folder = (run.ROOT / child['path']).parent
        validation = load(child_folder / 'validation.json')
        if not validation or validation['missing_or_invalid']:
            batch = run.submit_shard(child, key)
            batch = run.transport.api('batches/' + batch['id'], key)
            run.save(child_folder / 'status.json', batch)
            if batch['status'] in TERMINAL:
                run.collect_shard(child, batch, key, allow_partial=True)
            else:
                active = True
        for record in run.read_lines(child_folder / 'labels.jsonl'):
            if record['pmcid'] in labels:
                raise ValueError('Recovery attempted a PMCID that already has a valid response')
            labels[record['pmcid']] = record
    resolved = {run.VID + '::' + p for p in labels}
    if not resolved <= expected:
        raise ValueError('Unexpected recovered label identity')
    missing = sorted(expected - resolved)
    if missing and not active and len(children) < 3:
        child_folder = folder / f'recovery_{len(children) + 1:04d}'
        path = child_folder / 'requests.jsonl'
        subset = [r for r in requests if r['custom_id'] in missing]
        assert all(r['custom_id'].rsplit('::', 1)[1] not in labels for r in subset)
        run.transport.write_jsonl(path, subset)
        child = {'path': str(path.relative_to(run.ROOT)), 'requests': len(subset),
                 'sha256': run.transport.sha(path.read_bytes()), 'bytes': path.stat().st_size,
                 'parent_path': shard['path'], 'created_at': run.now(),
                 'pmcids': [r['custom_id'].rsplit('::', 1)[1] for r in subset],
                 'reason': 'Only original missing/invalid responses; all existing valid PMCID outputs excluded.'}
        run.save(child_folder / 'manifest.json', child)
        batch = run.submit_shard(child, key)
        run.save(child_folder / 'status.json', batch)
        children.append(child)
        active = True  # The new child's responses are collected on the next pass.
    run.transport.write_jsonl(folder / 'labels.jsonl', labels.values())
    run.save(folder / 'validation.json', {'expected': len(expected), 'valid': len(labels),
             'missing_or_invalid': missing, 'errors': (load(first_validation) or {}).get('errors', []),
             'batch_status': 'completed' if not missing else 'recovery_pending',
             'recovery_batches': len(children), 'recovery_active': active,
             'requires_attention': bool(missing and not active and len(children) >= 3)})
    run.save(folder / 'recovery_summary.json', {'updated_at': run.now(), 'original_requests': len(expected),
             'valid_original_responses_preserved': sum(1 for _ in run.read_lines(first_labels)),
             'valid_total': len(labels), 'unresolved': len(missing), 'recovery_batches': len(children),
             'retry_requests_submitted': sum(c['requests'] for c in children
                 if ((run.ROOT / c['path']).parent / 'submission.json').exists()),
             'all_valid_outputs_excluded_from_retries': True})
    return not missing
