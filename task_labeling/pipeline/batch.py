"""Persist immutable request batches and validate collected response identities."""

import json
import os
import re
import time
import uuid

from .common import emit, load, now, rows, save, sha, write_rows
from .scalar_parsers import parse_chat, parse_pod
from .transport import APIError, api, reconcile_submission

TERMINAL = {"completed", "cancelled", "expired", "failed"}
CONFIG_FAILURES = {
    "invalid_request",
    "invalid_request_error",
    "model_not_found",
    "insufficient_quota",
    "billing_hard_limit_reached",
}


def manifests(root):
    return [
        (path.parent, load(path))
        for path in sorted((root / "batches").glob("*/manifest.json"))
    ]


def prepare(root, cfg, task, items, kind="original", group=None):
    if not items:
        return
    base = root / "batches"
    number = max(
        (int(folder.name.split("_", 1)[0]) for folder in base.glob("[0-9]*_*")),
        default=0,
    )
    requests, index, size = [], [], 0

    def flush():
        nonlocal number, size
        number += 1
        path = base / f"{number:05d}_{task}_{kind}"
        path.mkdir()
        request_path, index_path = path / "requests.jsonl", path / "request_index.jsonl"
        write_rows(request_path, requests)
        write_rows(index_path, index)
        save(
            path / "manifest.json",
            {
                "task": task,
                "kind": kind,
                "group": group,
                "created_at": now(),
                "count": len(requests),
                "model": requests[0]["body"]["model"],
                "endpoint": requests[0]["url"],
                "requests_sha256": sha(request_path),
                "index_sha256": sha(index_path),
            },
        )
        requests.clear()
        index.clear()
        size = 0

    for request, meta in items:
        bytes_used = len(json.dumps(request, ensure_ascii=False).encode()) + 1
        if bytes_used > cfg["batch_max_bytes"]:
            raise ValueError(
                f"One label request exceeds the allowed shard size: {request['custom_id']}"
            )
        if requests and (
            len(requests) >= cfg["batch_max_requests"]
            or size + bytes_used > cfg["batch_max_bytes"]
        ):
            flush()
        requests.append(request)
        index.append(meta)
        size += bytes_used
    if requests:
        flush()


def check_shard(folder, manifest):
    if (
        sha(folder / "requests.jsonl") != manifest["requests_sha256"]
        or sha(folder / "request_index.jsonl") != manifest["index_sha256"]
    ):
        raise ValueError(f"A frozen label shard changed: {folder.name}")


def submit(root, folder, manifest, key, config):
    check_shard(folder, manifest)
    receipt_path = folder / "submission.json"
    if receipt_path.exists():
        return True
    upload_path = folder / "upload.json"
    upload = load(upload_path)
    if not upload:
        boundary = "TaskLabels" + uuid.uuid4().hex
        form = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="requests.jsonl"\r\n'
                "Content-Type: application/jsonl\r\n\r\n"
            ).encode()
            + (folder / "requests.jsonl").read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        upload = api(
            "files", key, form, "POST", "multipart/form-data; boundary=" + boundary
        )
        save(upload_path, upload)
    attempt = folder / "submission_attempt.json"
    old = load(attempt, {})
    if old and old["outcome"] != "definitively_rejected":
        reconcile_submission(folder, key, upload["id"])
        return True
    save(
        attempt,
        {
            "outcome": "unknown_until_receipt",
            "input_file_id": upload["id"],
            "started_at": now(),
        },
    )
    try:
        response = api(
            "batches",
            key,
            {
                "input_file_id": upload["id"],
                "endpoint": manifest["endpoint"],
                "completion_window": config["completion_window"],
                "metadata": {
                    "run": root.name,
                    "task": manifest["task"],
                    "part": folder.name,
                },
            },
            "POST",
        )
    except APIError as error:
        if error.status in {400, 401, 403, 404, 409, 422, 429}:
            rejection = {
                "outcome": "definitively_rejected",
                "http_status": error.status,
                "error": str(error),
                "at": now(),
            }
            save(folder / f"submission_rejection_{time.time_ns()}.json", rejection)
            save(attempt, rejection)
            if error.status == 429 or (
                error.status == 400
                and re.search("enqueued|queue|token.*limit", str(error), re.I)
            ):
                return False
        raise
    save(receipt_path, response)
    save(
        attempt,
        {
            "outcome": "receipt_saved",
            "batch_id": response["id"],
            "input_file_id": upload["id"],
        },
    )
    emit(
        "submitted",
        task=manifest["task"],
        part=folder.name,
        batch_id=response["id"],
        requests=manifest["count"],
    )
    return True


def outcome(task, raw, config, batch_status):
    response = raw.get("response") or {}
    body = response.get("body") or {}
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    error = raw.get("error") or body.get("error") or {}
    status = response.get("status_code")
    value = None
    if task == "pod":
        value, code, _ = parse_pod(raw)
    elif status == 200 and body.get("model") != config["expected_response_model"]:
        code = "model_mismatch"
    elif task == "icd":
        code = "request_error"
        if status == 200 and not error and not message.get("refusal"):
            code = (
                "valid"
                if choice.get("finish_reason") in {"stop", "tool_calls"}
                else "incomplete"
            )
    else:
        value, code = parse_chat(task, raw, config["expected_response_model"])
    codes = {
        entry.get("code")
        for entry in (batch_status.get("errors") or {}).get("data", [])
    }
    codes.add(error.get("code"))
    retryable = (
        code not in {"valid", "model_mismatch"}
        and status not in {400, 401, 403, 404, 422}
        and not codes.intersection(CONFIG_FAILURES)
    )
    return {
        "value": value,
        "valid": code == "valid",
        "status": code,
        "retryable": retryable,
        "message": message,
        "finish_reason": choice.get("finish_reason"),
        "http_status": status,
        "response_model": body.get("model"),
        "usage": body.get("usage"),
        "error": error or None,
    }


def collect(folder, manifest, key, config):
    receipt = load(folder / "submission.json")
    if not receipt or (folder / "collected.json").exists():
        return
    check_shard(folder, manifest)
    status = api("batches/" + receipt["id"], key)
    if (
        status["id"] != receipt["id"]
        or status.get("endpoint", manifest["endpoint"]) != manifest["endpoint"]
    ):
        raise ValueError(f"Unexpected Batch identity for {folder.name}")
    save(folder / "status.json", status)
    if status["status"] not in TERMINAL:
        return
    indexes = list(rows(folder / "request_index.jsonl"))
    expected = {item["custom_id"] for item in indexes}
    raw, digests = {}, {}
    for field, name in (
        ("output_file_id", "output.jsonl"),
        ("error_file_id", "errors.jsonl"),
    ):
        if not status.get(field):
            continue
        path = folder / name
        if not path.exists():
            pending = path.with_suffix(".download")
            pending.write_bytes(api("files/" + status[field] + "/content", key))
            os.replace(pending, path)
        digests[name] = sha(path)
        for record in rows(path):
            cid = record["custom_id"]
            if cid in raw or cid not in expected:
                raise ValueError(f"Unexpected or duplicate label response: {cid}")
            raw[cid] = record
    parsed = folder / "parsed.jsonl"
    write_rows(
        parsed,
        (
            index
            | outcome(manifest["task"], raw.get(index["custom_id"], {}), config, status)
            | {"part": folder.name, "batch_id": status["id"]}
            for index in indexes
        ),
    )
    digests[parsed.name] = sha(parsed)
    save(
        folder / "collected.json",
        {"status": status["status"], "count": len(indexes), "sha256": digests},
    )
