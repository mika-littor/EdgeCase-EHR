"""Render the recorded single-user-message forecast requests."""

import json
import re

from .common import text_sha

OPENAI_ENDPOINT = "/v1/responses"


def prompt_name(task):
    return "pod" if task in {"pod_all", "pod_positive"} else task


def build(profile, task, note, prompt, cap):
    model, effort = profile["model"], profile["effort"]
    provider = profile["provider"]
    identifier = "__".join(
        (profile.get("model_key", model), effort, task, note["pmcid"])
    )
    text = prompt.replace("{admission_note}", note["admission_note"])
    if provider == "openai":
        body = dict(
            model=model,
            reasoning={"effort": effort},
            store=False,
            input=text,
            max_output_tokens=cap,
        )
        return dict(custom_id=identifier, method="POST", url=OPENAI_ENDPOINT, body=body)
    if provider == "anthropic":
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", identifier):
            raise ValueError(f"Invalid Anthropic request identifier: {identifier}")
        if effort == "off":
            options = {"thinking": {"type": "disabled"}}
        else:
            options = {
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": effort},
            }
        return dict(
            custom_id=identifier,
            params=dict(
                model=model,
                messages=[{"role": "user", "content": text}],
                max_tokens=cap,
                **options,
            ),
        )
    if profile["kind"] == "gemma":
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": cap}
    else:
        body = {"prompt": text, "max_new_tokens": cap}
    return dict(
        model_key=profile["model_key"],
        effort=effort,
        custom_id=identifier,
        body=body,
        body_sha256=body_hash(body),
        task=task,
        pmcid=note["pmcid"],
        admission_sha256=note["admission_sha256"],
        prompt_sha256=text_sha(prompt),
    )


def body_hash(body):
    return text_sha(
        json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    )
