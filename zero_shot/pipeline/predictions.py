"""Read finished responses and apply the recorded strict output formats."""

import re

from . import hypotheses


def parse(task, text):
    if task == hypotheses.TASK:
        return hypotheses.parse(text)
    value = text.strip()
    if task.startswith("pod_"):
        if value == "None":
            return None
        if re.fullmatch(r"0|[1-9][0-9]*", value):
            return int(value)
        raise ValueError("Expected None or a nonnegative integer")
    if task in {"icd_codes", "diagnosis_text"}:
        if value == "None":
            return []
        if task == "icd_codes":
            category = r"[A-Z][0-9][A-Z0-9]"
            if not re.fullmatch(category + r"(?:, " + category + r")*", value):
                raise ValueError("Expected comma-separated ICD categories")
            result = value.split(", ")
        else:
            result = [line.strip() for line in value.splitlines()]
            if not result or any(
                not line or re.match(r"^(?:[0-9]+[.):]|[-*•]\s)", line)
                for line in result
            ):
                raise ValueError("Expected one diagnosis per line without list markers")
            if any(
                re.fullmatch(r"[A-Z][0-9][A-Z0-9](?:\.[A-Z0-9]+)?", line)
                for line in result
            ):
                raise ValueError("Expected a diagnosis name instead of a code")
        if len({line.casefold() for line in result}) != len(result):
            raise ValueError("Repeated diagnosis or code")
        return result
    if value not in {"0", "1"}:
        raise ValueError("Expected a binary forecast")
    return int(value)


def identity(part, key):
    return dict(
        custom_id=key,
        pmcid=key.rsplit("__", 1)[-1],
        task=part["task"],
        provider=part["provider"],
        model=part["model"],
        effort=part["effort"],
        prompt_sha256=part["prompt_sha256"],
        valid_output=False,
    )


def parse_finished(result, text):
    try:
        parsed = parse(result["task"], text)
    except ValueError as error:
        return dict(result, failure="invalid_format", format_error=str(error))
    result = dict(result, valid_output=True, parsed_prediction=parsed)
    if result["task"] == hypotheses.TASK:
        result["statements"] = parsed
    return result


def read_cloud(part, key, raw, *, parse_output=True):
    result = identity(part, key)
    if raw is None:
        return dict(result, failure="missing_terminal_output")
    if part["provider"] == "openai":
        response = raw.get("response") or {}
        body = response.get("body") or {}
        if response.get("status_code") != 200:
            error = raw.get("error") or body.get("error") or {}
            return dict(result, failure=error.get("code") or "request_error")
        blocks = [
            v
            for item in body.get("output", [])
            if item.get("type") == "message"
            for v in item.get("content", [])
        ]
        text = "".join(
            v.get("text", "") for v in blocks if v.get("type") == "output_text"
        )
        reason, complete = body.get("status"), body.get("status") == "completed"
        result.update(
            raw_text=text,
            finish_reason=reason,
            actual_model=body.get("model"),
            usage=body.get("usage"),
        )
        effort = (body.get("reasoning") or {}).get("effort")
        if effort != part["effort"]:
            return dict(
                result, failure="reasoning_effort_mismatch", actual_effort=effort
            )
        if any(v.get("type") == "refusal" for v in blocks):
            return dict(result, failure="refusal")
    else:
        outcome = raw["result"]
        if outcome["type"] != "succeeded":
            return dict(
                result,
                failure=(outcome.get("error") or {}).get("type") or outcome["type"],
            )
        body = outcome["message"]
        text = "".join(
            v.get("text", "")
            for v in body.get("content", [])
            if v.get("type") == "text"
        )
        reason, complete = (
            body.get("stop_reason"),
            body.get("stop_reason") == "end_turn",
        )
        result.update(
            raw_text=text,
            finish_reason=reason,
            actual_model=body.get("model"),
            usage=body.get("usage"),
        )
        if reason == "refusal":
            return dict(result, failure="refusal")
    actual = body.get("model") or ""
    if not re.fullmatch(
        re.escape(part["model"]) + r"(?:-\d{4}(?:-?\d{2}){2})?", actual
    ):
        return dict(result, failure="model_mismatch")
    if not complete:
        incomplete_reason = (body.get("incomplete_details") or {}).get("reason")
        if incomplete_reason:
            result["incomplete_reason"] = incomplete_reason
        if part["task"] == hypotheses.TASK:
            reason = incomplete_reason or reason
            return dict(result, failure=reason or "incomplete")
        return dict(result, failure="incomplete")
    return (
        parse_finished(result, text)
        if parse_output
        else dict(result, valid_output=True)
    )
