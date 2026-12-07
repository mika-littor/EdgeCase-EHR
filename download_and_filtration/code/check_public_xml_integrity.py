"""Read-only public-source diagnosis of the six quarantined PMC XML failures.

Saves diagnostics/quarantine copies only; does not relax checks or alter the
canonical XML cache, download ledger, credentials or eligibility decisions.
"""
import hashlib
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from run_context import ROOT
S3 = 'https://pmc-oa-opendata.s3.amazonaws.com/'
latest = {}
with (ROOT / 'data/download_ledger.jsonl').open(encoding='utf-8') as f:
    for line in f:
        if line.strip():
            row = json.loads(line)
            latest[row['pmcid']] = row
failures = [p for p, row in latest.items() if row['status'] == 'download_failed']
folder = ROOT / 'data/checksum_recovery'
folder.mkdir(exist_ok=True)
results = []
for pmcid in failures:
    result = {'pmcid': pmcid}
    try:
        cached_path = ROOT / f'data/article_metadata/{pmcid}.json'
        backup_path = folder / f'{pmcid}.metadata_before_version_rediscovery.json'
        cached = json.loads(cached_path.read_text(encoding='utf-8')) if cached_path.exists() else json.loads(backup_path.read_text(encoding='utf-8')) if backup_path.exists() else {}
        version = cached.get('version', 1)
        with urllib.request.urlopen(S3 + f'metadata/{pmcid}.{version}.json', timeout=60) as response:
            metadata = json.load(response)
        original_url = metadata['xml_url']
        url = S3 + original_url.removeprefix('s3://pmc-oa-opendata/') if original_url.startswith('s3://pmc-oa-opendata/') else original_url
        assert urllib.parse.urlsplit(url).hostname == 'pmc-oa-opendata.s3.amazonaws.com'
        request = urllib.request.Request(url, headers={'User-Agent': 'ThesisXMLIntegrityDiagnostic/1.0'})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
            headers = dict(response.headers)
        root = ET.fromstring(data)
        expected = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get('md5', [None])[0]
        actual = hashlib.md5(data).hexdigest()
        etag = next((v for k, v in headers.items() if k.lower() == 'etag'), '').strip('"')
        ids = [n.text for n in root.findall('.//article-id') if n.get('pub-id-type') in {'pmc', 'pmcid'}]
        result.update(metadata_md5=expected, actual_md5=actual, s3_etag=etag,
                      metadata_matches=(expected == actual), etag_matches=(etag == actual), article_ids=ids,
                      headers={k: v for k, v in headers.items() if k.lower() in {'etag', 'last-modified', 'content-length', 'content-encoding', 'content-md5', 'x-amz-checksum-sha256'}},
                      xml_sha256=hashlib.sha256(data).hexdigest(), metadata_version=metadata.get('version'))
        (folder / f'{pmcid}.quarantined_current.xml').write_bytes(data)
        (folder / f'{pmcid}.current_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    except Exception as exc:
        result['error'] = str(exc)
    results.append(result)
    print(json.dumps(result), flush=True)
report = {'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'canonical_cache_modified': False,
          'results': results}
(folder / 'public_xml_integrity_diagnostic.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
