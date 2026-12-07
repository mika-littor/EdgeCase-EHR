"""Prepare and route the model-backed outcome labels."""

from collections import defaultdict

from . import batch
from .common import rows, text_sha
from .inputs import SCALAR_TASKS
from .sections import scalar_text

CHAT_ENDPOINT = "/v1/chat/completions"
POD_ENDPOINT = "/v1/responses"


def task_id(task, pmcid):
    return f"{task}::{pmcid}"


def request(root, config, task, note):
    prompt = (root / "prompts" / f"{task}.txt").read_text(encoding="utf-8")
    text = scalar_text(task, note)
    messages = [
        {"role": "developer", "content": prompt},
        {"role": "user", "content": text},
    ]
    if task == "pod":
        body = {
            "model": config["pod_model"],
            "reasoning": {"effort": config["pod_reason"]},
            "max_output_tokens": config["pod_max_output_tokens"],
            "store": False,
            "input": messages,
        }
        endpoint = POD_ENDPOINT
    else:
        body = {
            "model": config["pinned_model"],
            "reasoning_effort": config["reason"],
            "max_completion_tokens": config["scalar_max_completion_tokens"],
            "messages": messages,
        }
        endpoint = CHAT_ENDPOINT
    cid = task_id(task, note["pmcid"])
    return (
        {"custom_id": cid, "method": "POST", "url": endpoint, "body": body},
        {
            "custom_id": cid,
            "pmcid": note["pmcid"],
            "ehr_sha256": note["ehr_sha256"],
            "input_sha256": text_sha(text),
        },
    )


def outcomes(shards):
    history, pending, registered = defaultdict(list), set(), {}
    for folder, manifest in shards:
        if manifest["task"] == "icd":
            continue
        for index in rows(folder / "request_index.jsonl"):
            cid = index["custom_id"]
            prior = registered.get(cid)
            if prior and (prior["ehr_sha256"], prior["input_sha256"]) != (
                index["ehr_sha256"],
                index["input_sha256"],
            ):
                raise ValueError(f"Scalar retry input changed: {cid}")
            registered[cid] = index
            if not (folder / "collected.json").exists():
                pending.add(cid)
        for parsed in rows(folder / "parsed.jsonl"):
            history[parsed["custom_id"]].append(parsed)
    values = {}
    for cid, attempts in history.items():
        valid = [row for row in attempts if row["valid"]]
        if len(valid) > 1:
            raise ValueError(f"A successful scalar request was repeated: {cid}")
        values[cid] = valid[0] if valid else attempts[-1]
    return values, history, pending, registered


def prepare(root, config, notes):
    values, history, pending, registered = outcomes(batch.manifests(root))
    for task in SCALAR_TASKS:
        if task not in config["tasks"]:
            continue
        original, retry = [], []
        for note in notes:
            pmcid = note["pmcid"]
            surgery = values.get(task_id("surgery", pmcid), {})
            if task == "pod" and (not surgery.get("valid") or surgery["value"] != 1):
                continue
            cid = task_id(task, pmcid)
            if cid not in registered:
                original.append(request(root, config, task, note))
            elif (
                cid not in pending
                and not values.get(cid, {}).get("valid")
                and len(history[cid]) <= config["max_recovery_attempts"]
                and values.get(cid, {}).get("retryable")
            ):
                original_body, index = request(root, config, task, note)
                index["retry_of"] = values[cid]["part"]
                retry.append((original_body, index))
        batch.prepare(root, config, task, original)
        batch.prepare(root, config, task, retry, kind="recovery")
