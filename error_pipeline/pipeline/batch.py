"""Prepare immutable request shards and retain Batch receipts, outputs and attempts."""

import json
import os
import re
import time
import uuid
from collections import Counter, defaultdict

from .common import (
    emit,
    load,
    now,
    rows,
    save,
    sha,
    text_sha as tsha,
    write_rows as write,
)
from .requests import payload, taskkey, user_text
from .transport import APIError, api, reconcile_submission

TERMINAL = {"completed", "failed", "expired", "cancelled"}


def manifests(root):
    return [
        (p.parent, load(p)) for p in sorted((root / "batches").glob("*/manifest.json"))
    ]


def prepare(root, cfg, cohort, stage, items, audit=0, kind="original"):
    if not items:
        return
    number = max(
        [
            int(f.name[:5])
            for f in (root / "batches").glob("[0-9][0-9][0-9][0-9][0-9]_*")
        ]
        + [0]
    )
    buffer = []
    size = 0

    def flush():
        nonlocal number, buffer, size
        if not buffer:
            return
        number += 1
        folder = root / "batches" / f"{number:05d}_{cohort}_{stage}_a{audit}_{kind}"
        assert not folder.exists()
        folder.mkdir()
        write(folder / "requests.jsonl", [x[0] for x in buffer])
        write(folder / "request_index.jsonl", [x[1] for x in buffer])
        meta = {
            "cohort": cohort,
            "stage": stage,
            "audit": audit,
            "kind": kind,
            "created_at": now(),
            "count": len(buffer),
            "model": cfg["cohorts"][cohort]["model"],
            "task_keys": [x[1]["task_key"] for x in buffer],
            "pmcids": [x[1]["pmcid"] for x in buffer],
            "requests_sha256": sha(folder / "requests.jsonl"),
            "index_sha256": sha(folder / "request_index.jsonl"),
            "request_bytes": (folder / "requests.jsonl").stat().st_size,
        }
        save(folder / "manifest.json", meta)
        buffer = []
        size = 0

    for item in items:
        key = taskkey(stage, cohort, item["pmcid"], audit)
        req = {
            "custom_id": key,
            "method": "POST",
            "url": cfg["endpoint"],
            "body": payload(root, cfg, cohort, stage, item["text"]),
        }
        raw = (json.dumps(req, ensure_ascii=False) + "\n").encode()
        assert len(raw) < cfg["batch_max_bytes"]
        if buffer and (
            len(buffer) >= cfg["batch_max_requests"]
            or size + len(raw) > cfg["batch_max_bytes"]
        ):
            flush()
        index = {
            "pmcid": item["pmcid"],
            "task_key": key,
            "custom_id": key,
            "input_text_sha256": tsha(item["text"]),
            "parent_sha256": item.get("parent_sha256"),
            "retry_of": item.get("retry_of"),
        }
        buffer.append((req, index))
        size += len(raw)
    flush()


def prepare_initial(root, cfg, cases):
    registered = set()
    for folder, m in manifests(root):
        if m["kind"] == "original":
            assert not registered.intersection(
                m["task_keys"]
            ), "Duplicate original registration"
            registered.update(m["task_keys"])
    for cohort, c in cfg["cohorts"].items():
        subset = [r for r in cases if r["cohort"] == cohort]
        for audit in range(1, c["audits"] + 1):
            items = [
                {"pmcid": r["pmcid"], "text": user_text(r)}
                for r in subset
                if taskkey("detection", cohort, r["pmcid"], audit) not in registered
            ]
            prepare(root, cfg, cohort, "detection", items, audit)


def submit(root, folder, meta, key, cfg):
    assert (
        sha(folder / "requests.jsonl") == meta["requests_sha256"]
        and sha(folder / "request_index.jsonl") == meta["index_sha256"]
    )
    if (folder / "submission.json").exists():
        return True
    uploaded = load(folder / "upload.json")
    if not uploaded:
        boundary = "ThesisError" + uuid.uuid4().hex
        body = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{root.name}_{folder.name}.jsonl"\r\nContent-Type: application/jsonl\r\n\r\n'
            ).encode()
            + (folder / "requests.jsonl").read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        uploaded = api(
            "files", key, body, "POST", "multipart/form-data; boundary=" + boundary
        )
        save(folder / "upload.json", uploaded)
    attempt = load(folder / "submission_attempt.json")
    if attempt and attempt.get("outcome") != "definitively_rejected":
        reconcile_submission(folder, key, uploaded["id"])
        return True
    save(
        folder / "submission_attempt.json",
        {
            "created_at": now(),
            "input_file_id": uploaded["id"],
            "outcome": "unknown_until_receipt",
        },
    )
    try:
        receipt = api(
            "batches",
            key,
            {
                "input_file_id": uploaded["id"],
                "endpoint": cfg["endpoint"],
                "completion_window": "24h",
                "metadata": {
                    "run": root.name,
                    "part": folder.name,
                    "cohort": meta["cohort"],
                    "stage": meta["stage"],
                    "audit": str(meta["audit"]),
                },
            },
            "POST",
        )
    except APIError as error:
        # Explicit 4xx response establishes rejection; preserve it before allowing a later attempt.
        if error.status in {400, 401, 403, 404, 409, 422, 429}:
            rejection = {
                "at": now(),
                "outcome": "definitively_rejected",
                "http_status": error.status,
                "detail": str(error),
                "input_file_id": uploaded["id"],
            }
            save(folder / f"submission_rejection_{time.time_ns()}.json", rejection)
            save(folder / "submission_attempt.json", rejection)
            if error.status == 429 or (
                error.status == 400
                and re.search("enqueued|queue|token.*limit", str(error), re.I)
            ):
                emit("queue_deferred", part=folder.name, detail=str(error))
                return False
        raise
    save(folder / "submission.json", receipt)
    save(
        folder / "submission_attempt.json",
        {
            "outcome": "receipt_saved",
            "batch_id": receipt["id"],
            "input_file_id": uploaded["id"],
        },
    )
    emit(
        "batch_submitted",
        part=folder.name,
        requests=meta["count"],
        model=meta["model"],
        batch_id=receipt["id"],
    )
    return True


def classify(raw, index, meta, cfg, batch):
    response = raw.get("response") or {}
    body = response.get("body") or {}
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = message.get("content") or ""
    if not isinstance(text, str):
        text = ""
    good = (
        response.get("status_code") == 200
        and bool(text.strip())
        and not message.get("refusal")
        and choice.get("finish_reason") == "stop"
    )
    model_ok = (
        body.get("model") == cfg["cohorts"][meta["cohort"]]["expected_response_model"]
    )
    state = (
        "success"
        if good and model_ok
        else "unexpected_model" if good else "technical_failure"
    )
    error = raw.get("error") or body.get("error")
    retryable = state == "technical_failure" and (
        not raw
        or response.get("status_code") in {408, 429, 500, 502, 503, 504}
        or choice.get("finish_reason") == "length"
    )
    codes = {r.get("code") for r in (batch.get("errors") or {}).get("data", [])}
    if codes.intersection(
        {
            "invalid_request",
            "invalid_request_error",
            "model_not_found",
            "insufficient_quota",
            "billing_hard_limit_reached",
        }
    ):
        retryable = False
    return index | {
        "cohort": meta["cohort"],
        "stage": meta["stage"],
        "audit": meta["audit"],
        "request_status": state,
        "text": text,
        "finish_reason": choice.get("finish_reason"),
        "response_model": body.get("model"),
        "usage": body.get("usage"),
        "http_status": response.get("status_code"),
        "error": error,
        "retryable": retryable,
    }


def collect(folder, meta, key, cfg):
    if (folder / "collected.json").exists():
        return
    receipt = load(folder / "submission.json")
    if not receipt:
        return
    status = api("batches/" + receipt["id"], key)
    save(folder / "status.json", status)
    if status["status"] not in TERMINAL:
        return
    raw = []
    hashes = {}
    for field, name in [
        ("output_file_id", "output.jsonl"),
        ("error_file_id", "errors.jsonl"),
    ]:
        if status.get(field):
            p = folder / name
            if not p.exists():
                tmp = p.with_name(name + ".download")
                tmp.write_bytes(api("files/" + status[field] + "/content", key))
                os.replace(tmp, p)
            raw += list(rows(p))
            hashes[name] = sha(p)
    index = list(rows(folder / "request_index.jsonl"))
    wanted = {x["custom_id"] for x in index}
    seen = {}
    for r in raw:
        assert (
            r["custom_id"] in wanted and r["custom_id"] not in seen
        ), "Unknown or duplicate response"
        seen[r["custom_id"]] = r
    parsed = [
        classify(seen.get(x["custom_id"], {}), x, meta, cfg, status) for x in index
    ]
    write(folder / "parsed.jsonl", parsed)
    save(
        folder / "collected.json",
        {
            "batch_id": status["id"],
            "terminal_status": status["status"],
            "count": len(parsed),
            "counts": dict(Counter(x["request_status"] for x in parsed)),
            "raw_hashes": hashes,
            "parsed_sha256": sha(folder / "parsed.jsonl"),
            "completed_at": now(),
            "native_request_counts": status.get("request_counts"),
            "errors": status.get("errors"),
        },
    )
    emit(
        "batch_collected",
        part=folder.name,
        counts=dict(Counter(x["request_status"] for x in parsed)),
    )


def histories(root):
    histories = defaultdict(list)
    registered = {}
    pending = set()
    for folder, m in manifests(root):
        idx = {r["task_key"]: r for r in rows(folder / "request_index.jsonl")}
        for k in m["task_keys"]:
            if k in registered:
                assert (
                    registered[k]["input_text_sha256"] == idx[k]["input_text_sha256"]
                ), "Recovery payload drift"
            registered[k] = idx[k] | {
                "part": folder.name,
                "stage": m["stage"],
                "cohort": m["cohort"],
                "audit": m["audit"],
            }
        if not (folder / "collected.json").exists():
            pending.update(m["task_keys"])
        for r in rows(folder / "parsed.jsonl"):
            histories[r["task_key"]].append(r | {"part": folder.name})
    return histories, registered, pending
