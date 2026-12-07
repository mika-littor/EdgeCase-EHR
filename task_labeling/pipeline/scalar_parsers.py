"""Parse the exact output contracts for binary, ternary, organ, and POD labels."""

import json
import re

ORGAN = dict(
    AHF="acute_heart_failure",
    ALI="acute_lung_injury",
    AKI="acute_kidney_injury",
    ALF="acute_liver_failure",
)


def parse_chat(task, raw, expected_model):
    response = raw.get("response") or {}
    body = response.get("body") or {}
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    if raw.get("error") or response.get("status_code") != 200:
        return None, "request_error"
    if body.get("model") != expected_model:
        raise ValueError("Unexpected clinical labeling model")
    if choice.get("finish_reason") != "stop" or message.get("refusal"):
        return None, "incomplete"
    value = (message.get("content") or "").strip()
    if task == "organ":
        try:
            labels = json.loads(value)
        except ValueError:
            return None, "invalid_format"
        if (
            isinstance(labels, dict)
            and labels.keys() == ORGAN.keys()
            and all(type(v) == int and v in {-1, 0, 1} for v in labels.values())
        ):
            return labels, "valid"
    elif re.fullmatch(
        r"-1|0|1" if task == "sepsis" or task.upper() in ORGAN else r"0|1", value
    ):
        return int(value), "valid"
    return None, "invalid_format"


def parse_pod(record):
    if record is None:
        return None, "missing", None
    response = record.get("response") or {}
    if record.get("error") or response.get("status_code") != 200:
        return None, "request_error", None
    body = response.get("body") or {}
    if not re.fullmatch(
        r"gpt-6\.2-sol(?:-\d{4}-\d{2}-\d{2})?", body.get("model") or ""
    ):
        return None, "model_mismatch", None
    if body.get("status") != "completed":
        return None, "refusal_or_incomplete", None
    messages = [
        item for item in body.get("output", []) if item.get("type") == "message"
    ]
    if (
        len(messages) != 1
        or messages[0].get("role") != "assistant"
        or messages[0].get("status") != "completed"
    ):
        return None, "refusal_or_incomplete", None
    content = messages[0].get("content", [])
    if len(content) != 1 or content[0].get("type") != "output_text":
        return None, "refusal_or_incomplete", None
    raw = content[0].get("text")
    if isinstance(raw, str) and re.fullmatch(r"-1|0|[1-9][0-9]*", raw):
        return int(raw), "valid", raw
    return None, "invalid_format", raw
