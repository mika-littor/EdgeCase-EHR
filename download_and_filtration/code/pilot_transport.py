"""Portable, isolated filtration rerun; original project scripts remain untouched."""
from __future__ import annotations

import calendar
import hashlib
import json
import re
import runpy
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, timedelta

from run_context import CONFIG, ROOT
S3 = "https://pmc-oa-opendata.s3.amazonaws.com/"
START = date.fromisoformat(CONFIG["start_date"])
END = date.fromisoformat(CONFIG["end_date"])
META = runpy.run_path(str(ROOT / "source_snapshot/filter_metadata.py"))
CLEAN = runpy.run_path(str(ROOT / "source_snapshot/combine_filtered_cases.py"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def get(url, retries=4):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PMC-Case-Report-Filtration/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or e.code not in {429, 500, 502, 503, 504}:
                raise
            if attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
        time.sleep(2 ** attempt)


def search_window(start, end):
    term = (f'{start:%Y/%m/%d}:{end:%Y/%m/%d}[dp] AND '
            '(cc_by-nc_license[filter] OR cc_by-nc-sa_license[filter] OR '
            'cc_by-nc-nd_license[filter]) NOT pmc embargo[filter]')
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "pmc", "term": term, "retmode": "json", "retmax": 10000, "tool": "ThesisFiltrationRerun"})
    cache = ROOT / "data/search" / f"{start}_{end}.json"
    if cache.exists():
        obj = json.loads(cache.read_text(encoding="utf-8"))
    else:
        obj = json.loads(get(url))
        write_json(cache, obj)
        time.sleep(0.4)  # NCBI without an API key: fewer than 3 requests per second.
    result = obj["esearchresult"]
    if result.get("errorlist") and any(result["errorlist"].values()):
        raise ValueError(f"NCBI query error: {result['errorlist']}")
    count = int(result["count"])
    if count > 10000:
        if start == end:
            raise ValueError("More than 10,000 PMC results in one day; cannot enumerate this window with a date split.")
        mid = start + (end - start) // 2
        return search_window(start, mid) + search_window(mid + timedelta(days=1), end)
    ids = result["idlist"]
    if len(ids) != count:
        raise ValueError("Incomplete NCBI search result")
    return ids


def publication_window(article):
    dates = []
    for n in article.findall("./front/article-meta/pub-date"):
        typ = n.get("pub-type", "")
        fmt = n.get("publication-format", "")
        dtype = n.get("date-type", "")
        if typ not in {"epub", "ppub"} and not (fmt in {"electronic", "print"} and dtype in {"pub", ""}):
            continue  # Collection, acceptance and received dates are not first publication.
        year = n.findtext("year")
        if not year or not year.isdigit():
            continue
        month = n.findtext("month")
        day = n.findtext("day")
        try:
            y = int(year)
            if month and month.isdigit():
                m = int(month)
                lo = date(y, m, int(day)) if day and day.isdigit() else date(y, m, 1)
                hi = lo if day and day.isdigit() else date(y, m, calendar.monthrange(y, m)[1])
            else:
                lo, hi = date(y, 1, 1), date(y, 12, 31)
            dates.append((lo, hi, ET.tostring(n, encoding="unicode")))
        except ValueError:
            continue
    if not dates:
        return False, {"reason": "no_publication_date"}
    # An earlier electronic publication must not be masked by a later print date.
    earliest_lo = min(d[0] for d in dates)
    earliest_hi = min(d[1] for d in dates)
    valid = earliest_lo >= START and earliest_hi <= END
    return valid, {"earliest_publication_lower": str(earliest_lo),
                   "earliest_publication_upper": str(earliest_hi),
                   "publication_date_xml": [d[2] for d in dates]}


def https_url(url):
    if url.startswith("s3://pmc-oa-opendata/"):
        return S3 + url[len("s3://pmc-oa-opendata/"):]
    if urllib.parse.urlsplit(url).hostname != "pmc-oa-opendata.s3.amazonaws.com":
        raise ValueError("Unexpected XML host")
    return url


def download_one(pmcid):
    xml_path = ROOT / "data/xml/PMC_downloads" / f"{pmcid}.xml"
    meta_path = ROOT / "data/article_metadata" / f"{pmcid}.json"
    try:
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            try:
                meta = json.loads(get(S3 + f"metadata/{pmcid}.1.json"))
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
                listing = ET.fromstring(get(S3 + "?" + urllib.parse.urlencode(
                    {"list-type": 2, "prefix": pmcid + ".", "delimiter": "/"})))
                prefixes = [n.text.rstrip("/") for n in listing.findall("{*}CommonPrefixes/{*}Prefix")]
                candidates = [json.loads(get(S3 + f"metadata/{p}.json")) for p in sorted(prefixes)]
                candidates = [x for x in candidates if x.get("is_pmc_openaccess") and not x.get("is_manuscript")]
                if not candidates:
                    return {"pmcid": pmcid, "status": "no_published_open_version"}, None
                meta = candidates[0]
            write_json(meta_path, meta)
        if not meta.get("is_pmc_openaccess") or meta.get("is_manuscript"):
            return {"pmcid": pmcid, "status": "wrong_version_type"}, None
        if "NC" not in meta.get("license_code", "").upper():
            return {"pmcid": pmcid, "status": "outside_noncommercial_group"}, None
        url = https_url(meta["xml_url"])
        if not xml_path.exists():
            data = get(url)
            md5 = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("md5", [None])[0]
            if md5 and hashlib.md5(data).hexdigest() != md5:
                raise ValueError("XML MD5 checksum mismatch")
            ET.fromstring(data)
            xml_path.parent.mkdir(parents=True, exist_ok=True)
            xml_path.write_bytes(data)
        data = xml_path.read_bytes()
        article = ET.fromstring(data)
        if article.tag != "article":
            article = next((n for n in article.iter() if META["local_tag"](n.tag) == "article"), None)
        if article is None:
            raise ValueError("No article element")
        base = {"pmcid": pmcid, "xml_sha256": sha(data), "xml_url": url,
                "version": meta["version"], "license_code": meta["license_code"],
                "article_type": article.get("article-type"), "xml_path": str(xml_path.relative_to(ROOT))}
        if article.get("article-type") != "case-report":
            return {**base, "status": "non_case_report"}, None
        ok, publication = publication_window(article)
        if not ok:
            return {**base, **publication, "status": "publication_date_rejected"}, None
        is_case, record, error = META["parse_case_report_xml"](str(xml_path))
        if error or not is_case or not record:
            return {**base, "status": "extraction_failed", "error": error}, None
        return {**base, **publication, "status": "eligible_metadata_candidate"}, record
    except Exception as e:
        return {"pmcid": pmcid, "status": "download_failed", "error": str(e)}, None


def api(path, key, payload=None, method="GET", content_type="application/json"):
    data = json.dumps(payload).encode() if payload is not None and not isinstance(payload, bytes) else payload
    req = urllib.request.Request("https://api.openai.com/v1/" + path, data=data, method=method,
                                 headers={"Authorization": "Bearer " + key, "Content-Type": content_type})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
            return data if path.endswith("/content") else json.loads(data)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace").replace(key, "[REDACTED]")
        detail = re.sub(r"sk-[A-Za-z0-9_*-]+", "[REDACTED]", detail)
        raise RuntimeError(f"OpenAI HTTP {e.code}: {detail}") from None


def key_from_file(key_path):
    text = key_path.read_text(encoding="utf-8-sig").strip()
    match = re.search(r"sk-[A-Za-z0-9_-]+", text)
    if not match:
        raise ValueError("No OpenAI key found in specified file")
    return match.group(0)


def normalize(text, version):
    value = text.strip()
    if value.startswith("```"):
        value = "\n".join(value.splitlines()[1:-1]).strip()
    if version.startswith("filter_v1_"):
        if not re.fullmatch(r"\d+", value):
            raise ValueError("Count response is not a nonnegative integer")
        count = int(value)
        return {"label": int(count == 1), "patient_count": count}
    obj = json.loads(value)
    if type(obj.get("label")) is not int or obj["label"] not in {0, 1}:
        raise ValueError("Invalid binary label")
    if "criteria_verification" in obj:
        criteria = obj["criteria_verification"]
        names = {"english", "one_primary_human_case", "central_case_focus", "detailed_clinical_narrative"}
        if set(criteria) != names or not all(type(v) is bool for v in criteria.values()):
            raise ValueError("Invalid checklist booleans")
        if obj["label"] != int(all(criteria.values())):
            raise ValueError("Checklist and label disagree")
        if set(obj.get("failed_criteria", [])) != {n for n, v in criteria.items() if not v}:
            raise ValueError("Failed criteria disagree with checklist")
    return obj
