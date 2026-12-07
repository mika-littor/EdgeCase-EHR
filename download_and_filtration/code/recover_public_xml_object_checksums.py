"""Recover official public S3 objects using their verified current object digest.

For stale metadata checksums, require conditional HTTPS retrieval, current S3
ETag == computed MD5, unchanged quarantined SHA-256, valid XML, and exact PMCID.
Original metadata and its mismatched checksum remain preserved and qualified.
No credentials or authenticated APIs are used.
"""
import hashlib
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from run_context import ROOT
folder = ROOT / 'data/checksum_recovery'
diagnostic = json.loads((folder / 'public_xml_integrity_diagnostic.json').read_text(encoding='utf-8'))
results = []
for item in diagnostic['results']:
    pmcid = item['pmcid']
    if not item.get('etag_matches'):
        results.append({'pmcid': pmcid, 'status': 'requires_fresh_metadata_version_discovery'})
        continue
    assert re.fullmatch(r'[0-9a-f]{32}', item['s3_etag']), 'Multipart or non-MD5 ETag rejected'
    meta_path = folder / f'{pmcid}.current_metadata.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    url = meta['xml_url']
    if url.startswith('s3://pmc-oa-opendata/'):
        url = 'https://pmc-oa-opendata.s3.amazonaws.com/' + url[len('s3://pmc-oa-opendata/'):]
    assert urllib.parse.urlsplit(url).hostname == 'pmc-oa-opendata.s3.amazonaws.com'
    request = urllib.request.Request(url, headers={'If-Match': '"' + item['s3_etag'] + '"',
                                                 'User-Agent': 'ThesisPMCVerifiedObjectRecovery/1.0'})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
        current_etag = response.headers.get('ETag', '').strip('"')
    assert current_etag == item['s3_etag'] == hashlib.md5(data).hexdigest()
    assert hashlib.sha256(data).hexdigest() == item['xml_sha256']
    article = ET.fromstring(data)
    ids = [n.text for n in article.findall('.//article-id') if n.get('pub-id-type') in {'pmc', 'pmcid'}]
    assert pmcid in ids
    target = ROOT / f'data/xml/PMC_downloads/{pmcid}.xml'
    if target.exists():
        assert hashlib.sha256(target.read_bytes()).hexdigest() == item['xml_sha256']
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.verified.tmp')
        temporary.write_bytes(data)
        temporary.replace(target)
    record = {'pmcid': pmcid, 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'method': 'Conditional HTTPS retrieval from official PMC S3; current object ETag equals computed MD5; SHA-256 and exact PMCID verified.',
              'source_url': url, 'xml_sha256': item['xml_sha256'], 'current_s3_object_md5': current_etag,
              'stale_metadata_md5': item['metadata_md5'], 'metadata_checksum_mismatch_preserved': True,
              'source_metadata_modified': False, 'eligibility_rules_changed': False,
              'documentation': 'https://docs.aws.amazon.com/AmazonS3/latest/API/API_Object.html'}
    (folder / f'{pmcid}.integrity_recovery.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    results.append({'pmcid': pmcid, 'status': 'verified_current_public_object_cached', 'xml_sha256': item['xml_sha256']})
    print(json.dumps(results[-1]), flush=True)
# A .1 metadata object was removed upstream. Preserve the local stale cache and
# let the original downloader discover available published versions afresh.
for item in diagnostic['results']:
    if item.get('error') == 'HTTP Error 404: Not Found':
        cached = ROOT / f'data/article_metadata/{item["pmcid"]}.json'
        backup = folder / f'{item["pmcid"]}.metadata_before_version_rediscovery.json'
        if cached.exists() and not backup.exists():
            cached.rename(backup)
(folder / 'verified_public_object_recovery_report.json').write_text(json.dumps({
    'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'results': results,
    'credentials_used': False, 'metadata_and_clinical_eligibility_rules_unchanged': True}, indent=2), encoding='utf-8')
