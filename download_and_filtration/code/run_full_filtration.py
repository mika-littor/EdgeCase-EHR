"""Full enumeration followed by the frozen V4 filter and original clinical cleaning.

Requires pandas. The pipeline writes to the selected run directory.
Only the explicitly requested `run`/`filter` phases create paid model batches.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pilot_transport as transport
import paper_reporting
import package_final_dataset

from run_context import CONFIG, ROOT

VID = CONFIG['version_id']
PILOT = Path(CONFIG['pilot_cache']) if CONFIG.get('pilot_cache') else None
COHORT = ROOT / 'data/cohort_all.jsonl'


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)


def read_lines(path):
    if path.exists():
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def status(stage, **details):
    progress = {'stage': stage, 'updated_at': now(), **details}
    save(ROOT / 'status.json', progress)
    paper_reporting.progress_report(ROOT, CONFIG, progress)
    print(json.dumps({'stage': stage, **details}), flush=True)


def cached_download(pmcid):
    if PILOT is not None:
        # Reuse the pilot's exact XML/metadata snapshot without modifying its files.
        for relative in [f'data/article_metadata/{pmcid}.json', f'data/xml/PMC_downloads/{pmcid}.xml']:
            source, dest = PILOT / relative, ROOT / relative
            if relative.startswith('data/article_metadata/') and (ROOT / f'data/checksum_recovery/{pmcid}.metadata_before_version_rediscovery.json').exists():
                continue
            if source.exists() and not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
    # A killed process may leave a partially written metadata/XML cache. Retry it.
    metadata = ROOT / f'data/article_metadata/{pmcid}.json'
    xml = ROOT / f'data/xml/PMC_downloads/{pmcid}.xml'
    if metadata.exists():
        try:
            json.loads(metadata.read_text(encoding='utf-8'))
        except (ValueError, UnicodeError):
            metadata.unlink()
    if xml.exists():
        try:
            transport.ET.fromstring(xml.read_bytes())
        except (transport.ET.ParseError, UnicodeError):
            xml.unlink()
    recovery_path = ROOT / f'data/checksum_recovery/{pmcid}.integrity_recovery.json'
    recovery = json.loads(recovery_path.read_text(encoding='utf-8')) if recovery_path.exists() else None
    if recovery and xml.exists() and sha256_file(xml) != recovery['xml_sha256']:
        raise ValueError('Previously integrity-verified recovered XML changed: ' + pmcid)
    item, record = transport.download_one(pmcid)
    if recovery and item.get('xml_sha256') == recovery['xml_sha256']:
        item['integrity_recovery'] = recovery
    return item, record


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def download(retry_round=0):
    manifest_path = ROOT / 'data/cohort_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('complete'):
            if transport.sha(COHORT.read_bytes()) != manifest['cohort_sha256']:
                raise ValueError('Frozen cohort hash changed; refusing to replace a completed cohort.')
            status('download_complete', **manifest)
            return
    status('enumerating', start_date=CONFIG['start_date'], end_date=CONFIG['end_date'])
    pool_path = ROOT / 'data/search_pool.json'
    if pool_path.exists():
        pool = json.loads(pool_path.read_text(encoding='utf-8'))
    else:
        found = transport.search_window(transport.START, transport.END)
        pool = sorted({'PMC' + x for x in found}, key=lambda x: int(x[3:]))
        save(pool_path, pool)
    ledger_path = ROOT / 'data/download_ledger.jsonl'
    ledger_path.touch(exist_ok=True)  # An empty search still has a complete, empty ledger.
    # Discard a trailing partial write before appending to the resumed ledger.
    if ledger_path.exists() and ledger_path.stat().st_size:
        with ledger_path.open('r+b') as ledger:
            position = ledger.seek(0, os.SEEK_END)
            while position:
                ledger.seek(position - 1)
                if ledger.read(1) == b'\n':
                    break
                position -= 1
            ledger.truncate(position)
    previous = {row['pmcid']: row for row in read_lines(ledger_path)}
    counts = Counter(previous[p]['status'] for p in pool if p in previous)
    needed = [p for p in pool if p not in previous or previous[p]['status'] == 'download_failed']
    status('downloading', search_pool_n=len(pool), remaining=len(needed), processed=len(previous))
    with concurrent.futures.ThreadPoolExecutor(max_workers=CONFIG['download_workers']) as executor:
        for offset in range(0, len(needed), 100):
            if shutil.disk_usage(ROOT).free < 5 * 2**30:
                raise RuntimeError('Less than 5 GiB free; download stopped safely. Resume after freeing space.')
            chunk = needed[offset:offset + 100]
            results = executor.map(cached_download, chunk)
            with ledger_path.open('a', encoding='utf-8') as out:
                for item, _record in results:
                    out.write(json.dumps(item, ensure_ascii=False) + '\n')
                    out.flush()
                    if item['pmcid'] in previous:
                        counts[previous[item['pmcid']]['status']] -= 1
                    previous[item['pmcid']] = item
                    counts[item['status']] += 1
            status('downloading', search_pool_n=len(pool), processed=len(previous),
                   remaining=len(needed) - min(offset + 100, len(needed)), counts=dict(counts))
    counts = Counter(previous[p]['status'] for p in pool)
    if counts['download_failed']:
        if retry_round < 2:
            status('retrying_failed_downloads', remaining=counts['download_failed'], retry_round=retry_round + 1)
            return download(retry_round + 1)
        raise RuntimeError(f"{counts['download_failed']} downloads remain unresolved; rerun to retry. No model calls made.")
    selected = 0
    with COHORT.open('w', encoding='utf-8') as out, (ROOT / 'data/cohort_provenance.jsonl').open('w', encoding='utf-8') as provenance:
        for pmcid in pool:
            item = previous[pmcid]
            if item['status'] != 'eligible_metadata_candidate':
                continue
            xml_path = ROOT / item['xml_path']
            if transport.sha(xml_path.read_bytes()) != item['xml_sha256']:
                raise ValueError(f'XML hash changed: {pmcid}')
            is_case, record, error = transport.META['parse_case_report_xml'](str(xml_path))
            if error or not is_case or not record or record['pmcid'] != pmcid:
                raise ValueError(f'Extraction failure or mismatched PMCID: {pmcid}: {error}')
            out.write(json.dumps(record, ensure_ascii=False) + '\n')
            provenance.write(json.dumps(item, ensure_ascii=False) + '\n')
            selected += 1
    manifest = {'complete': True, 'config': CONFIG, 'search_pool_n': len(pool),
                'cohort_n': selected, 'download_counts': dict(counts),
                'cohort_sha256': transport.sha(COHORT.read_bytes()),
                'created_at': now(), 'sampling': 'None: complete enumeration; no 500-case stopping rule.',
                'cached_source': str(PILOT) if PILOT else None,
                'publication_dates': 'Earliest publication interval must lie wholly within the configured range.',
                'metadata_extraction': 'Frozen pilot parse_case_report_xml; no title, language, or clinical prefilter.'}
    manifest['xml_downloaded_and_verified_n'] = sum('xml_sha256' in previous[p] for p in pool)
    manifest['xml_files_stored_n'] = sum(1 for _ in (ROOT / 'data/xml/PMC_downloads').glob('*.xml'))
    paper_reporting.download_audit(ROOT, previous, pool)
    save(manifest_path, manifest)
    status('download_complete', **manifest)


def request_for(case, prompt):
    pmcid = case['pmcid']
    return {'custom_id': f'{VID}::{pmcid}', 'method': 'POST', 'url': '/v1/chat/completions',
            'body': {'model': CONFIG['model'], 'reasoning_effort': CONFIG['reasoning_effort'],
                     'max_completion_tokens': 4096, 'prompt_cache_key': VID,
                     'messages': [{'role': 'developer', 'content': prompt},
                                  {'role': 'user', 'content': case['content'].strip()}]}}


def prepare():
    manifest = json.loads((ROOT / 'data/cohort_manifest.json').read_text(encoding='utf-8'))
    if not manifest['complete'] or transport.sha(COHORT.read_bytes()) != manifest['cohort_sha256']:
        raise ValueError('Complete, verified download required before preparing requests.')
    prompt = (ROOT / 'prompts' / (VID + '.txt')).read_text(encoding='utf-8')
    plan_path = ROOT / 'request_preview/plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        if plan['cohort_sha256'] != manifest['cohort_sha256'] or plan['prompt_sha256'] != transport.sha(prompt.encode()):
            raise ValueError('Frozen request plan no longer matches input.')
        for shard in plan['shards']:
            if transport.sha((ROOT / shard['path']).read_bytes()) != shard['sha256']:
                raise ValueError('Frozen request shard hash mismatch.')
        return plan
    shards, buffer, byte_count, seen = [], [], 0, set()

    def flush():
        nonlocal buffer, byte_count
        if not buffer:
            return
        path = ROOT / 'request_preview' / f'part_{len(shards) + 1:04d}' / 'requests.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b''.join(buffer))
        shards.append({'path': str(path.relative_to(ROOT)), 'requests': len(buffer),
                       'bytes': byte_count, 'sha256': transport.sha(path.read_bytes())})
        buffer, byte_count = [], 0

    for case in read_lines(COHORT):
        pmcid = case['pmcid']
        if pmcid in seen or not case['content'].strip():
            raise ValueError(f'Duplicate or empty input: {pmcid}')
        seen.add(pmcid)
        line = (json.dumps(request_for(case, prompt), ensure_ascii=False) + '\n').encode()
        if len(line) > CONFIG['batch_max_bytes']:
            raise ValueError(f'Single request exceeds shard size: {pmcid}')
        if buffer and (len(buffer) >= CONFIG['batch_max_requests'] or byte_count + len(line) > CONFIG['batch_max_bytes']):
            flush()
        buffer.append(line)
        byte_count += len(line)
    flush()
    if len(seen) != manifest['cohort_n']:
        raise ValueError('Cohort size mismatch.')
    plan = {'version_id': VID, 'model': CONFIG['model'], 'requests': len(seen), 'shards': shards,
            'cohort_sha256': manifest['cohort_sha256'], 'prompt_sha256': transport.sha(prompt.encode()),
            'created_at': now()}
    save(plan_path, plan)
    status('prepared', requests=len(seen), shards=len(shards))
    return plan


def submit_shard(shard, key):
    path = ROOT / shard['path']
    folder = path.parent
    submission = folder / 'submission.json'
    if submission.exists():
        return json.loads(submission.read_text(encoding='utf-8'))
    if transport.sha(path.read_bytes()) != shard['sha256']:
        raise ValueError('Request hash mismatch.')
    upload_path = folder / 'upload.json'
    if upload_path.exists():
        upload = json.loads(upload_path.read_text(encoding='utf-8'))
    else:
        boundary = 'ThesisFullBatch' + uuid.uuid4().hex
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="requests.jsonl"\r\n'
                'Content-Type: application/jsonl\r\n\r\n').encode() + path.read_bytes() + f'\r\n--{boundary}--\r\n'.encode()
        upload = transport.api('files', key, body, 'POST', 'multipart/form-data; boundary=' + boundary)
        save(upload_path, upload)
    attempt = folder / 'submission_attempt.json'
    if attempt.exists():
        # Recover ambiguous submissions across all pages; never issue a second POST blindly.
        cursor = ''
        while True:
            page = transport.api('batches?limit=100' + cursor, key)
            match = next((b for b in page['data'] if b.get('input_file_id') == upload['id']), None)
            if match:
                save(submission, match)
                return match
            if not page.get('has_more'):
                break
            cursor = '&after=' + page['data'][-1]['id']
        raise RuntimeError('Ambiguous prior batch creation; inspect before retrying.')
    save(attempt, {'input_file_id': upload['id'], 'created_at': now()})
    result = transport.api('batches', key, {'input_file_id': upload['id'], 'endpoint': '/v1/chat/completions',
                           'completion_window': '24h', 'metadata': {'run': ROOT.name, 'version': VID,
                           'part': folder.name}}, 'POST')
    save(submission, result)
    return result


def collect_shard(shard, batch, key, allow_partial=False):
    folder = (ROOT / shard['path']).parent
    for field, filename in [('output_file_id', 'output.jsonl'), ('error_file_id', 'errors.jsonl')]:
        if batch.get(field) and not (folder / filename).exists():
            data = transport.api('files/' + batch[field] + '/content', key)
            (folder / filename).write_bytes(data)
    expected = {r['custom_id'] for r in read_lines(ROOT / shard['path'])}
    results, errors = {}, []
    for row in read_lines(folder / 'output.jsonl'):
        cid = row.get('custom_id')
        if cid not in expected or cid in results:
            raise ValueError('Unexpected or duplicate response identity.')
        try:
            response = row['response']
            if response['status_code'] != 200:
                raise ValueError(f"HTTP {response['status_code']}")
            choice = response['body']['choices'][0]
            if choice['finish_reason'] != 'stop':
                raise ValueError('Truncated response')
            content = choice['message']['content']
            parsed = transport.normalize(content, VID)
            if 'criteria_verification' not in parsed:
                raise ValueError('V4 checklist missing')
            results[cid] = {'pmcid': cid.rsplit('::', 1)[1], 'prompt_version': VID, **parsed,
                            'assistant_content': content, 'usage': response['body'].get('usage'),
                            'returned_model': response['body'].get('model'),
                            'response_id': response['body'].get('id'),
                            'response_created': response['body'].get('created')}
        except Exception as e:
            errors.append({'custom_id': cid, 'error': str(e)})
    missing = sorted(expected - set(results))
    save(folder / 'validation.json', {'expected': len(expected), 'valid': len(results),
                                     'missing_or_invalid': missing, 'errors': errors, 'batch_status': batch['status']})
    transport.write_jsonl(folder / 'labels.jsonl', results.values())
    if (missing or batch['status'] != 'completed') and not allow_partial:
        raise RuntimeError(f'{folder.name}: {len(missing)} unresolved requests; successful outputs preserved. No whole-batch retry.')


def finalize_labels(plan, labels):
    """Finalize both sequential and incrementally submitted filtration runs."""
    counts = Counter()
    out_dir = ROOT / 'results' / VID
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'combined_for_annotation.jsonl').open('w', encoding='utf-8') as combined, \
         (out_dir / 'filtered_cases.jsonl').open('w', encoding='utf-8') as filtered, \
         (out_dir / 'removed_by_cleaning.jsonl').open('w', encoding='utf-8') as removed:
        for case in read_lines(COHORT):
            label = labels[case['pmcid']]
            combined.write(json.dumps({**case, **label}, ensure_ascii=False) + '\n')
            counts['positive' if label['label'] else 'negative'] += 1
            if label['label']:
                cleaned = transport.CLEAN['clean_case_content'](case['content'])
                if cleaned:
                    filtered.write(json.dumps({'pmcid': case['pmcid'], 'title': case['article_title'],
                                               'content': cleaned}, ensure_ascii=False) + '\n')
                    counts['retained_after_cleaning'] += 1
                else:
                    removed.write(json.dumps(case, ensure_ascii=False) + '\n')
                    counts['removed_by_cleaning'] += 1
    if len(labels) != plan['requests']:
        raise ValueError('Final label count mismatch')
    save(out_dir / 'statistics.json', {'input_n': plan['requests'], 'counts': dict(counts),
                                     'accuracy': None, 'note': 'Full-data outputs are not independently annotated.'})
    paper_reporting.final_audit(ROOT, CONFIG, plan, labels, counts)
    package_final_dataset.finalize(ROOT)
    status('complete', input_n=plan['requests'], filter_counts=dict(counts))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['download', 'prepare'])
    args = parser.parse_args()
    lock = ROOT / 'running.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('Run lock exists; check its process before resuming.')
    with os.fdopen(fd, 'w') as f:
        f.write(str(os.getpid()))
    try:
        if args.phase == 'download':
            download()
        else:
            prepare()
    except Exception as e:
        status('stopped_with_error', error=str(e))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
