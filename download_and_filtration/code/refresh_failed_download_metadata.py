"""Refresh public PMC metadata only for checksum failures; retain prior snapshots.

Does not append to the live download ledger. The download worker's targeted
retry will record any recovered article using the unchanged eligibility checks.
"""
import hashlib
import json
import urllib.parse
import xml.etree.ElementTree as ET
import run_full_filtration as run
import streaming_filter as stream

failed = [row for row in stream.ledger_snapshot().values()
          if row['status'] == 'download_failed' and row.get('error') == 'XML MD5 checksum mismatch']
results = []
folder = run.ROOT / 'data/checksum_recovery'
folder.mkdir(parents=True, exist_ok=True)
for row in failed:
    pmcid = row['pmcid']
    item = {'pmcid': pmcid, 'checked_at': run.now()}
    try:
        path = run.ROOT / f'data/article_metadata/{pmcid}.json'
        old_bytes = path.read_bytes()
        old = json.loads(old_bytes)
        current = json.loads(run.transport.get(run.transport.S3 + f"metadata/{pmcid}.{old['version']}.json"))
        url = run.transport.https_url(current['xml_url'])
        xml = run.transport.get(url)
        expected = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get('md5', [None])[0]
        actual = hashlib.md5(xml).hexdigest()
        ET.fromstring(xml)
        item.update(current_md5=expected, actual_md5=actual,
                    cached_metadata_sha256=run.transport.sha(old_bytes),
                    fresh_metadata_sha256=run.transport.sha(json.dumps(current, sort_keys=True).encode()))
        if not expected or expected != actual:
            item['status'] = 'still_unresolved_no_cache_replaced'
        else:
            backup = folder / f'{pmcid}.prior_metadata.json'
            if not backup.exists():
                backup.write_bytes(old_bytes)
            run.save(path, current)
            destination = run.ROOT / f'data/xml/PMC_downloads/{pmcid}.xml'
            destination.parent.mkdir(parents=True, exist_ok=True)
            temp = destination.with_suffix('.verified.tmp')
            temp.write_bytes(xml)
            temp.replace(destination)
            item.update(status='verified_cache_refreshed_for_download_worker_retry', xml_sha256=run.transport.sha(xml))
    except Exception as exc:
        item.update(status='unresolved', error=str(exc))
    results.append(item)
    print(json.dumps(item), flush=True)
run.save(folder / 'recovery_report.json', {'checked_at': run.now(), 'results': results,
         'eligibility_rules_changed': False, 'live_ledger_appended': False,
         'note': 'Only integrity-verified public-source cache updates. Final statuses recorded by download worker retry.'})
