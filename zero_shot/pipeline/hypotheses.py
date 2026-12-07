"""The full-discharge-note zero-shot conclusions and hypotheses arm."""

import re

from .common import text_sha
from .requests import OPENAI_ENDPOINT, body_hash

TASK = "conclusions"
CLOUD_TOKEN_CAP = 8192
SHARD_REQUEST_LIMITS = {"openai": 500, "anthropic": 1000}


def discharge_record(row):
    pmcid = row["pmcid"]
    if (
        row.get("discarded")
        or row.get("upstream_excluded")
        or row.get("pipeline_status", "complete") != "complete"
    ):
        raise ValueError(
            f"The discharge note is excluded or still needs upstream work: {pmcid}"
        )
    note = row.get("ehr", row.get("generated_ehr_after_correction"))
    if not isinstance(note, str) or not note.strip():
        raise ValueError(
            f"The conclusions arm needs a full corrected discharge note: {pmcid}"
        )
    digest = text_sha(note)
    expected = row.get("corrected_ehr_sha256")
    if expected is None and "ehr" in row:
        expected = row.get("ehr_sha256")
    if expected and expected != digest:
        raise ValueError(f"Corrected discharge note hash mismatch: {pmcid}")
    return {"pmcid": pmcid, "discharge_note": note, "discharge_sha256": digest}


def token_cap(profile):
    if profile["provider"] != "gpu" or (
        profile["kind"] == "gemma" and profile["effort"] == "on"
    ):
        return CLOUD_TOKEN_CAP
    return 2048


def build(profile, note, prompt, cap):
    model, effort, case = profile["model"], profile["effort"], note["pmcid"]
    content = prompt.replace("{discharge_note}", note["discharge_note"])
    identifier = f"{model}__{effort}__{case}"
    if profile["provider"] == "openai":
        body = {
            "model": model,
            "reasoning": {"effort": effort},
            "store": False,
            "max_output_tokens": cap,
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": content}]}
            ],
        }
        return {
            "custom_id": identifier,
            "method": "POST",
            "url": OPENAI_ENDPOINT,
            "body": body,
        }
    if profile["provider"] == "anthropic":
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", identifier):
            raise ValueError(f"Invalid Anthropic request identifier: {identifier}")
        thinking = (
            {"thinking": {"type": "disabled"}}
            if effort == "off"
            else {
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "medium"},
            }
        )
        params = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": cap,
            **thinking,
        }
        return {"custom_id": identifier, "params": params}
    model_key = profile["model_key"]
    if profile["kind"] == "gemma":
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": cap}
    else:
        body = {"prompt": content, "max_new_tokens": cap}
    return {
        "model_key": model_key,
        "effort": effort,
        "task": TASK,
        "pmcid": case,
        "custom_id": f"{model_key}__{effort}__{case}",
        "body": body,
        "body_sha256": body_hash(body),
        "prompt_sha256": text_sha(prompt),
    }


def parse(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines == ["None"]:
        return []
    if not lines or any(
        line == "None" or re.match(r"^(?:[-*•]|\d+[.)])\s|^```", line) for line in lines
    ):
        raise ValueError(
            "Output does not use the requested one-statement-per-line format"
        )
    return lines
