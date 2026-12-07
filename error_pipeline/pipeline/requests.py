"""The recorded Chat Completions body and clinical input serialization."""

import json

from .schemas import CORRECTION_SCHEMA, VERIFICATION_SCHEMA


def taskkey(stage, cohort, pmcid, audit=0):
    return f"{cohort}::{stage}::{audit}::{pmcid}"


def payload(root, cfg, cohort, stage, text):
    b = {
        "model": cfg["cohorts"][cohort]["model"],
        "reasoning_effort": cfg["reasoning_effort"],
        "max_completion_tokens": cfg["max_completion_tokens"],
        "messages": [
            {
                "role": "system" if stage == "detection" else "developer",
                "content": (root / f"prompts/{stage}.txt")
                .read_text(encoding="utf8")
                .rstrip("\n"),
            },
            {"role": "user", "content": text},
        ],
    }
    if stage == "detection":
        b["temperature"] = cfg["detection_temperature"]
    else:
        b["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "hc_" + stage,
                "strict": True,
                "schema": (
                    CORRECTION_SCHEMA if stage == "correction" else VERIFICATION_SCHEMA
                ),
            },
        }
    return b


def user_text(source, **extra):
    fields = {
        "case_report": source["case_report"],
        "generated_EHR": source["generated_ehr"],
    } | extra
    return "\n\n".join(
        f"<{k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</{k}>"
        for k, v in fields.items()
    )
