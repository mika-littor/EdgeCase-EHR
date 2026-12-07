"""Parse detector XML and count at most one vote per audit and normalized section."""

import re
from collections import defaultdict
from xml.etree import ElementTree as ET

from .sections import normalize
from .requests import taskkey


def strip_fences(text):
    return re.sub(
        r"^\s*```(?:xml|text)?\s*\n?|\n?```\s*$", "", text.strip(), flags=re.I
    )


def xml_root(text):
    text = strip_fences(text)
    match = re.search(r"<root\b.*?</root>", text, re.S | re.I)
    if match:
        text = match.group(0)
    text = re.sub(r"&(?!#\d+;|#x[0-9a-fA-F]+;|amp;|lt;|gt;|quot;|apos;)", "&amp;", text)
    return ET.fromstring(text)


def parse_audit(text):
    try:
        root = xml_root(text)
        flags = [
            (node.text or "").strip().upper() for node in root.findall("./flags/FLAG")
        ]
        if not flags or any(flag not in {"NONE", "EHR_ERROR"} for flag in flags):
            raise ValueError("Missing or unexpected flags")
        entries = []
        for node in root.findall("./discrepancies/discrepancy"):
            d = {
                k: (
                    "".join(node.find(k).itertext()).strip()
                    if node.find(k) is not None
                    else ""
                )
                for k in ("section", "description", "ehr_quote", "case_quote")
            }
            if normalize(d["section"]) == "NONE":
                continue
            if not all(d.values()):
                raise ValueError("Incomplete discrepancy evidence")
            d["section"] = normalize(d["section"])
            entries.append(d)
        if ("EHR_ERROR" in flags) != bool(entries):
            raise ValueError("Flag/evidence disagreement")
        return {
            "parse_status": "valid",
            "flagged": bool(entries),
            "discrepancies": entries,
        }
    except (ET.ParseError, ValueError) as error:
        return {
            "parse_status": "unparsed",
            "flagged": None,
            "discrepancies": [],
            "parse_error": str(error),
        }


def detection(record, cohort, outcomes, alias_parses):
    audits = []
    votes = defaultdict(set)
    evidence = defaultdict(list)
    for a in range(1, cohort["audits"] + 1):
        key = taskkey("detection", record["cohort"], record["pmcid"], a)
        r = outcomes.get(key)
        parsed = (
            (alias_parses.get(key) or parse_audit(r["text"]))
            if r and r["request_status"] == "success"
            else {
                "parse_status": "request_failed",
                "flagged": None,
                "discrepancies": [],
            }
        )
        audits.append(
            (r or {"request_status": "missing_response"}) | parsed | {"audit_run": a}
        )
        for finding in parsed.get("discrepancies", []):
            votes[finding["section"]].add(a)
            if finding not in evidence[finding["section"]]:
                evidence[finding["section"]].append(finding)
    sections = [
        {"section": s, "batch_support": len(v), "evidence": evidence[s]}
        for s, v in sorted(votes.items())
        if len(v) >= cohort["threshold"]
    ]
    complete = all(a["parse_status"] == "valid" for a in audits)
    n = len(sections)
    return record | {
        "model": cohort["model"],
        "detection_audits": cohort["audits"],
        "detection_threshold": cohort["threshold"],
        "audits": audits,
        "detection_status": "valid" if complete else "incomplete",
        "flagged": bool(sections) if complete else None,
        "consensus_sections": sections,
        "consistent_section_count": n,
        "consensus_category": (
            (
                "no_finding"
                if n == 0
                else (
                    "one_finding"
                    if n == 1
                    else "two_findings" if n == 2 else "discarded_more_than_two"
                )
            )
            if complete
            else "detection_incomplete"
        ),
        "discarded": complete and n > 2,
        "correction_eligible": complete and n in (1, 2),
    }


def report_for(record):
    findings = []
    for section in record["consensus_sections"]:
        for finding in section["evidence"]:
            findings.append(
                finding
                | {
                    "finding_id": f"F{len(findings)+1:03d}",
                    "section_batch_support": section["batch_support"],
                }
            )
    report = {
        "voting_unit": "normalized_ehr_section",
        "threshold": record.get("detection_threshold", 3),
        "audits": record.get("detection_audits", 5),
        "consensus_sections": [s["section"] for s in record["consensus_sections"]],
        "findings": findings,
    }
    if record.get("detection_fallback_accepted"):
        report.update(
            audits=record["effective_valid_detection_audits"],
            scheduled_audits=5,
            valid_audit_run_ids=record["valid_detection_audit_run_ids"],
            fallback_policy=record["detection_fallback_policy"],
        )
    return report
