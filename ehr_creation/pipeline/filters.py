"""Response routing and diagnosis and schema audits from the production runner."""

import re
from collections import Counter

PROCEDURE_HEADER = "Major Surgical or Invasive Procedure"
PARENT_HEADERS = (
    "Allergies",
    "Chief Complaint",
    PROCEDURE_HEADER,
    "History of Present Illness",
    "Past Medical History",
    "Social History",
    "Family History",
    "Physical Exam",
    "Pertinent Results",
    "Brief Hospital Course",
    "Medications on Admission",
    "Discharge Diagnosis",
)
EXTENSION_HEADERS = tuple(
    header for header in PARENT_HEADERS if header != PROCEDURE_HEADER
)


def rejected(text):
    value = text.strip().upper()
    return any(
        marker in value
        for marker in [
            "[UNPROCESSABLE_CASE]",
            "ERROR: INVALID INPUT",
            "ERROR: AMBIGUOUS ANCHOR EVENT",
            "ERROR: UNCERTAIN SECTION ASSIGNMENT",
            "NOT A CASE REPORT. COULD NOT CONVERT",
            "MORE THAN ONE CASE REPORTS. COULD NOT CONVERT",
        ]
    )


def diagnosis(text):
    lines = text.splitlines()
    for i, line in enumerate(lines):
        value = re.sub(r"^[#*\s\[]+|[\]*:\s]+$", "", line).upper()
        if value in (
            "HOSPITALIZATION DIAGNOSES",
            "DISCHARGE DIAGNOSIS",
            "DISCHARGE DIAGNOSES",
        ):
            body = []
            for following in lines[i + 1 :]:
                if re.match(
                    r"^\s*(?:#+\s*)?(?:\[[A-Z ]+\]|[A-Z][A-Za-z /]+):\s*$", following
                ):
                    break
                if following.strip():
                    body.append(following.strip())
            return "\n".join(body).strip()
    return ""


def classify(raw, expected, stage, batch):
    response = raw.get("response") or {}
    body = response.get("body") or {}
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = message.get("content") or ""
    finish = choice.get("finish_reason")
    if not isinstance(text, str):
        text = ""
    valid = (
        response.get("status_code") == 200
        and bool(text.strip())
        and finish == "stop"
        and not message.get("refusal")
    )
    status = (
        "success"
        if valid and not rejected(text)
        else "model_rejection" if valid else "technical_failure"
    )
    error = raw.get("error") or body.get("error") or {}
    missing = not raw
    codes = {x.get("code") for x in ((batch.get("errors") or {}).get("data") or [])}
    retryable = status == "technical_failure" and (
        response.get("status_code") in {408, 429, 500, 502, 503, 504}
        or (missing and batch.get("status") in {"completed", "expired", "failed"})
    )
    if codes.intersection(
        {
            "invalid_request",
            "invalid_request_error",
            "model_not_found",
            "invalid_json_line",
            "invalid_json",
            "insufficient_quota",
            "billing_hard_limit_reached",
        }
    ):
        retryable = False
    return {
        "pmcid": expected["pmcid"],
        "custom_id": expected["custom_id"],
        "stage": stage,
        "status": status,
        "model_output": text,
        "finish_reason": finish,
        "response_model": body.get("model"),
        "usage": body.get("usage"),
        "http_status": response.get("status_code"),
        "error": error,
        "missing_response": missing,
        "retryable": retryable,
        "batch_error_codes": sorted(x for x in codes if x),
        "input_text_sha256": expected["input_text_sha256"],
        "parent_draft_sha256": expected.get("parent_draft_sha256"),
    }


def section_headers(lines, headers):
    for index, line in enumerate(lines):
        normalized = re.sub(r"^[#*\s\[]+", "", line).strip()
        for h in headers:
            if re.match(re.escape(h) + r"\]?\s*\**\s*:", normalized, re.I):
                yield index, h
                break


def header_audit(text, cohort):
    headers = PARENT_HEADERS if cohort == "parent" else EXTENSION_HEADERS
    found = [header for _, header in section_headers(text.splitlines(), headers)]
    return {
        "missing_headers": [h for h in headers if h not in found],
        "duplicate_headers": [h for h, c in Counter(found).items() if c > 1],
        "headers_in_expected_order": tuple(found) == headers,
        "anchor_header_in_final": bool(
            re.search(r"^\s*\[?ANCHOR EVENT\]?\s*:", text, re.I | re.M)
        ),
    }
