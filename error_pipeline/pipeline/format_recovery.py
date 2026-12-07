"""Audit the documented format-only detector recovery and consensus exception."""

import re
from xml.etree import ElementTree as ET

from .common import text_sha
from .detection import parse_audit, xml_root
from .sections import normalize, section_spans

EXTENDED_ATTEMPTS = 5


def quote_content(value):
    value = value.strip()
    if len(value) >= 2 and (value[0], value[-1]) in [
        ('"', '"'),
        ("'", "'"),
        ("“", "”"),
        ("‘", "’"),
    ]:
        value = value[1:-1]
    return value


def review(text, record):
    """No clinical acceptance: verify sole schema defect and traceable evidence."""
    strict = parse_audit(text)
    issues = []
    findings = []
    if (
        strict["parse_status"] != "unparsed"
        or strict.get("parse_error") != "Missing or unexpected flags"
    ):
        return {"accepted": False, "issues": ["not_the_authorized_flag_failure"]}
    try:
        root = xml_root(text)
        flags = root.findall("./flags/FLAG")
        if len(flags) != 1 or (flags[0].text or "").strip() != "OMISSION":
            issues.append("not_exactly_one_OMISSION_flag")
        if root.tag != "root" or [n.tag for n in root] != ["flags", "discrepancies"]:
            issues.append("unexpected_root_fields")
        if len(root.find("flags")) != 1:
            issues.append("unexpected_flag_fields")
        sections = {s[0] for s in section_spans(record["generated_ehr"])}
        for node in root.findall("./discrepancies/discrepancy"):
            if sorted(n.tag for n in node) != sorted(
                ["section", "description", "ehr_quote", "case_quote"]
            ):
                issues.append("unexpected_discrepancy_fields")
            finding = {
                k: (
                    "".join(node.find(k).itertext()).strip()
                    if node.find(k) is not None
                    else ""
                )
                for k in ["section", "description", "ehr_quote", "case_quote"]
            }
            if not all(finding.values()):
                issues.append("missing_evidence_field")
            if not re.match(
                r"^\[(HALLUCINATION|TEMPORAL_LEAKAGE|SECTION_ASSIGNMENT|OMISSION)\]\[(MAJOR|MINOR)\]",
                finding["description"],
            ):
                issues.append("bad_category_or_severity")
            if normalize(finding["section"]) not in sections:
                issues.append("unknown_section")
            eq = quote_content(finding["ehr_quote"])
            cq = quote_content(finding["case_quote"])
            if not eq or eq == "NONE" or eq not in record["generated_ehr"]:
                issues.append("ehr_quote_not_exact")
            if not cq or cq == "NONE" or cq not in record["case_report"]:
                issues.append("source_quote_not_exact")
            findings.append(finding)
        if not findings:
            issues.append("empty_findings")
        if not issues:
            # Ephemeral validation view only. The saved text is never serialized back.
            flags[0].text = "EHR_ERROR"
            parsed = parse_audit(ET.tostring(root, encoding="unicode"))
            if parsed["parse_status"] != "valid":
                issues.append("another_strict_parser_failure")
    except (ET.ParseError, ValueError, TypeError, AttributeError) as e:
        issues.append("malformed_XML_or_fields:" + str(e))
    return {"accepted": not issues, "issues": sorted(set(issues)), "findings": findings}


def recover_alias(task, attempts, record, expected_model, review_log):
    for response in reversed(attempts):
        if (
            response["request_status"] != "success"
            or response["response_model"] != expected_model
            or response["finish_reason"] != "stop"
        ):
            continue
        text = response["text"]
        digest = text_sha(text)
        identity = f"{task}/{digest}"
        reviewed = review(text, record)
        review_log[identity] = {
            "accepted": reviewed["accepted"],
            "issues": reviewed["issues"],
            "ehr_sha256": record["ehr_sha256"],
            "source_sha256": record["source_sha256"],
            "raw_sha256": digest,
            "part": response["part"],
            "finish_reason": response["finish_reason"],
            "model": response["response_model"],
            "task_key": task,
        }
        if not reviewed["accepted"]:
            continue
        xml = xml_root(text)
        xml.find("./flags/FLAG").text = "EHR_ERROR"
        repaired = parse_audit(ET.tostring(xml, encoding="unicode"))
        if repaired["parse_status"] != "valid":
            raise ValueError(f"Format-only repair did not validate for {task}")
        return (
            response,
            {
                **repaired,
                "flag_alias_accepted": True,
                "original_flag": "OMISSION",
                "effective_flag": "EHR_ERROR",
                "strict_parse_status": "unparsed",
                "raw_text_sha256": digest,
            },
            identity,
        )
    return None


def exhausted_consensus(record, histories, pending):
    if record["detection_status"] == "valid" or len(record["audits"]) != 5:
        return None
    valid = [item for item in record["audits"] if item["parse_status"] == "valid"]
    invalid = [item for item in record["audits"] if item["parse_status"] != "valid"]
    if len(valid) not in (3, 4):
        return None
    tasks = [item.get("task_key") for item in invalid]
    if any(
        task in pending or len(histories.get(task, ())) < EXTENDED_ATTEMPTS
        for task in tasks
    ):
        return None
    if any(
        item["request_status"] != "success" or item["parse_status"] != "unparsed"
        for item in invalid
    ):
        return None
    clear = sum(not item["discrepancies"] for item in valid)
    count = record["consistent_section_count"]
    if clear < 3 and count == 0:
        return None
    details = {
        "pmcid": record["pmcid"],
        "source_sha256": record["source_sha256"],
        "constructed_ehr_sha256": record["ehr_sha256"],
        "scheduled_audits": 5,
        "valid_audits": len(valid),
        "valid_slots": [item["audit_run"] for item in valid],
        "invalid_slots": [item["audit_run"] for item in invalid],
        "invalid_slot_attempts": {task: len(histories[task]) for task in tasks},
        "no_finding_votes": clear,
        "consensus_sections": {
            section["section"]: section["batch_support"]
            for section in record["consensus_sections"]
        },
        "audit_output_sha256": {
            str(item["audit_run"]): text_sha(item["text"]) for item in record["audits"]
        },
    }
    record.update(
        detection_fallback_accepted=True,
        detection_fallback_policy="three_agree_after_exhausted_format_retries",
        effective_valid_detection_audits=len(valid),
        valid_detection_audit_run_ids=details["valid_slots"],
        detection_status="valid",
        flagged=bool(count),
        discarded=count > 2,
        correction_eligible=count in (1, 2),
        consensus_category=(
            ("no_finding", "one_finding", "two_findings")[count]
            if count <= 2
            else "discarded_more_than_two"
        ),
    )
    return details
