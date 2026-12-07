"""Submit sealed judge batches and store identity-checked terminal results."""

import json
import re

from zero_shot.pipeline import cloud
from zero_shot.pipeline.common import load, save, sha, write_rows, rows

from .protocols import ENDPOINT, encode

TERMINAL = {"completed", "failed", "expired", "cancelled"}
NON_RETRYABLE_CODES = {
    "invalid_request",
    "invalid_request_error",
    "model_not_found",
    "insufficient_quota",
    "billing_hard_limit_reached",
}


def part_details(part):
    return {
        "provider": "openai",
        "task": f"judge_stage_{part['stage']}",
        "file": part["file"],
        "sha256": part["digest"],
        "requests": part["count"],
    }


def parse_response(raw, request, judges, stage, entry, attempt):
    if raw is None:
        return {"failure": "missing_terminal_output", "retryable": True}
    transport = raw.get("response") or {}
    body = transport.get("body") or {}
    status = transport.get("status_code")
    if raw.get("error") or status != 200:
        code = (raw.get("error") or body.get("error") or {}).get("code")
        return {
            "failure": code or "request_error",
            "http_status": status,
            "retryable": (
                status not in {400, 401, 403, 404, 422}
                and code not in NON_RETRYABLE_CODES
            ),
        }
    expected = request["body"]
    model = body.get("model") or ""
    expected_model = expected["model"]
    correct_model = (
        model == "gpt-5.4-2026-03-05"
        if expected_model == "gpt-5.4"
        else bool(
            re.fullmatch(re.escape(expected_model) + r"(?:-\d{4}-\d{2}-\d{2})?", model)
        )
    )
    if (
        not correct_model
        or (body.get("reasoning") or {}).get("effort")
        != expected["reasoning"]["effort"]
    ):
        return {
            "failure": "model_or_reasoning_mismatch",
            "response_model": model,
            "retryable": False,
        }
    provenance = {
        "response_id": body.get("id"),
        "response_model": model,
        "usage": body.get("usage"),
    }
    if body.get("status") != "completed":
        failure = (
            (body.get("incomplete_details") or {}).get("reason")
            or body.get("status")
            or "incomplete"
        )
        return {**provenance, "failure": failure, "retryable": True}
    blocks = [
        block
        for item in body.get("output", [])
        if item.get("type") == "message"
        for block in item.get("content", [])
    ]
    if any(block.get("type") == "refusal" for block in blocks):
        return {**provenance, "failure": "refusal", "retryable": False}
    text = "".join(
        block.get("text", "") for block in blocks if block.get("type") == "output_text"
    )
    try:
        result = judges.parse(stage, entry, text, attempt)
    except (ValueError, TypeError) as error:
        return {**provenance, "failure": str(error), "retryable": True}
    return {**provenance, "result": result}


def collect(db, root, judges, part, key):
    path = root / part["file"]
    folder = path.parent
    receipt = load(folder / "submission.json")
    if not receipt:
        return
    status = cloud.api("batches/" + receipt["id"], key)
    if (status["id"], status.get("endpoint"), status.get("input_file_id")) != (
        receipt["id"],
        ENDPOINT,
        receipt.get("input_file_id"),
    ):
        raise ValueError(f"OpenAI Batch identity mismatch: {folder.name}")
    save(folder / "status.json", status)
    if status["status"] not in TERMINAL:
        return
    if sha(path) != part["digest"]:
        raise ValueError(f"Frozen judge request shard changed: {path.name}")
    requests = {row["custom_id"]: row for row in rows(path)}
    jobs = {
        job["id"]: job
        for job in db.execute("SELECT * FROM jobs WHERE part=?", (part["number"],))
    }
    if requests.keys() != jobs.keys() or len(requests) != part["count"]:
        raise ValueError(
            f"Judge requests do not reconcile with the ledger: {folder.name}"
        )
    received, digests = {}, {}
    for field, filename in (
        ("output_file_id", "output.jsonl"),
        ("error_file_id", "errors.jsonl"),
    ):
        if not status.get(field):
            continue
        out = folder / filename
        if not out.exists():
            temporary = out.with_suffix(".download")
            temporary.write_bytes(cloud.api(f"files/{status[field]}/content", key))
            temporary.replace(out)
        digests[filename] = sha(out)
        for raw in rows(out):
            cid = raw["custom_id"]
            if cid not in requests or cid in received:
                raise ValueError(f"Duplicate or unknown judge response ID: {cid}")
            received[cid] = raw
    results = []
    codes = {
        error.get("code") for error in (status.get("errors") or {}).get("data", [])
    }
    with db:
        for cid, job in jobs.items():
            record = parse_response(
                received.get(cid),
                requests[cid],
                judges,
                part["stage"],
                json.loads(job["payload"]),
                job["attempts"],
            )
            if codes.intersection(NON_RETRYABLE_CODES) and "failure" in record:
                record["retryable"] = False
            resolved = "result" in record
            db.execute(
                "UPDATE jobs SET part=NULL,result=?,failure=?,retryable=? WHERE stage=? AND id=?",
                (
                    encode(record["result"], True) if resolved else None,
                    record.get("failure"),
                    int(record.get("retryable", False)),
                    part["stage"],
                    cid,
                ),
            )
            results.append({"id": cid, "attempt": job["attempts"], **record})
        write_rows(folder / "judgments.jsonl", results)
        digests["judgments.jsonl"] = sha(folder / "judgments.jsonl")
        save(
            folder / "collected.json",
            {
                "batch_id": status["id"],
                "requests_sha256": part["digest"],
                "sha256": digests,
            },
        )
        db.execute("UPDATE parts SET collected=1 WHERE number=?", (part["number"],))


def pending_parts(db):
    return list(db.execute("SELECT * FROM parts WHERE collected=0 ORDER BY number"))


def submit_batches(db, root, config, key):
    for part in pending_parts(db):
        if ((root / part["file"]).parent / "submission.json").is_file():
            continue
        if not cloud.submit(root, part_details(part), config, key):
            break
