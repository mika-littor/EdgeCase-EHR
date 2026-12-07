"""Request sharding, OpenAI Batch transport, submission receipts and response collection."""

import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter

from .common import load, now, rows, save, sha, text_sha, write_rows
from .filters import classify

TERMINAL = {"completed", "failed", "expired", "cancelled"}


class APIError(RuntimeError):
    def __init__(self, status, detail):
        self.status = status
        super().__init__(f"OpenAI HTTP {status}: {detail}")


def redact(s, key=""):
    if key:
        s = s.replace(key, "[REDACTED]")
    return re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", s)


def api(path, key, payload=None, method="GET", content_type="application/json"):
    data = (
        json.dumps(payload).encode()
        if payload is not None and not isinstance(payload, bytes)
        else payload
    )
    req = urllib.request.Request(
        "https://api.openai.com/v1/" + path,
        data=data,
        method=method,
        headers={"Authorization": "Bearer " + key, "Content-Type": content_type},
    )
    # Never automatically retry writes. Batch creation has explicit reconciliation below.
    for attempt in range(3 if method == "GET" else 1):
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                content = response.read()
            return content if path.endswith("/content") else json.loads(content)
        except urllib.error.HTTPError as e:
            detail = redact(e.read().decode("utf8", errors="replace"), key)
            if (
                method == "GET"
                and e.code in {408, 429, 500, 502, 503, 504}
                and attempt < 2
            ):
                time.sleep(2**attempt)
                continue
            raise APIError(e.code, detail) from None
        except Exception as e:
            if method == "GET" and attempt < 2:
                time.sleep(2**attempt)
                continue
            raise RuntimeError(redact(str(e), key)) from None


def manifests(root):
    return [
        (p.parent, load(p)) for p in sorted((root / "batches").glob("*/manifest.json"))
    ]


def prepare_shards(root, stage, inputs, cfg, kind="original", retry_of=None):
    number = max(
        [int(p.name[:4]) for p in (root / "batches").glob("[0-9][0-9][0-9][0-9]_*")]
        + [0]
    )
    out = []
    buffer = []
    size = 0
    (root / "batches").mkdir(exist_ok=True)
    maxn = (
        cfg["recovery_max_requests"]
        if kind == "recovery"
        else cfg["batch_max_requests"]
    )
    prompt = (root / f"prompts/stage_{stage:02d}.txt").read_text(encoding="utf8")

    def flush():
        nonlocal buffer, size, number
        if not buffer:
            return
        number += 1
        folder = root / "batches" / f"{number:04d}_stage{stage}_{kind}"
        assert not folder.exists()
        folder.mkdir()
        write_rows(folder / "requests.jsonl", [v[0] for v in buffer])
        write_rows(folder / "request_index.jsonl", [v[1] for v in buffer])
        meta = {
            "stage": stage,
            "kind": kind,
            "created_at": now(),
            "count": len(buffer),
            "pmcids": [v[1]["pmcid"] for v in buffer],
            "requests_sha256": sha(folder / "requests.jsonl"),
            "index_sha256": sha(folder / "request_index.jsonl"),
            "prompt_sha256": text_sha(prompt),
            "source_input_sha256": cfg["input_sha256"],
            "request_bytes": (folder / "requests.jsonl").stat().st_size,
            "model": cfg["model"],
            "retry_of": retry_of or {},
        }
        save(folder / "manifest.json", meta)
        out.append(folder)
        buffer = []
        size = 0

    for item in inputs:
        cid = f'ehr_stage{stage}::{item["pmcid"]}'
        req = {
            "custom_id": cid,
            "method": "POST",
            "url": cfg["endpoint"],
            "body": {
                "model": cfg["model"],
                "reasoning_effort": cfg["reasoning_effort"],
                "max_completion_tokens": cfg["max_completion_tokens"],
                "messages": [
                    {"role": "developer", "content": prompt},
                    {"role": "user", "content": item["text"]},
                ],
            },
        }
        raw = (json.dumps(req, ensure_ascii=False) + "\n").encode()
        if len(raw) > cfg["batch_max_bytes"]:
            raise ValueError("One request exceeds batch byte limit: " + item["pmcid"])
        if buffer and (len(buffer) >= maxn or size + len(raw) > cfg["batch_max_bytes"]):
            flush()
        index = {
            "pmcid": item["pmcid"],
            "custom_id": cid,
            "input_text_sha256": text_sha(item["text"]),
            "parent_draft_sha256": item.get("parent_draft_sha256"),
        }
        buffer.append((req, index))
        size += len(raw)
    flush()
    return out


def reconcile_submission(folder, key, fileid):
    cursor = None
    found = []
    while True:
        page = api("batches?limit=100" + ("&after=" + cursor if cursor else ""), key)
        found.extend(b for b in page["data"] if b.get("input_file_id") == fileid)
        if not page.get("has_more"):
            break
        cursor = page["data"][-1]["id"]
    if len(found) > 1:
        save(folder / "ambiguous_multiple_batches.json", found)
        raise RuntimeError(
            "Multiple remote batches reference this input file; manual reconciliation required."
        )
    if found:
        save(folder / "submission.json", found[0])
        return found[0]
    raise RuntimeError(
        "Ambiguous batch creation has no recovered receipt. Preserved attempt; no automatic re-creation: "
        + str(folder)
    )


def submit(root, folder, meta, key, cfg):
    assert sha(folder / "requests.jsonl") == meta["requests_sha256"]
    assert sha(folder / "request_index.jsonl") == meta["index_sha256"]
    if (folder / "submission.json").exists():
        return load(folder / "submission.json")
    uploaded = load(folder / "upload.json")
    if not uploaded:
        boundary = "ThesisConstruction" + uuid.uuid4().hex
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
    if (folder / "submission_attempt.json").exists():
        return reconcile_submission(folder, key, uploaded["id"])
    save(
        folder / "submission_attempt.json",
        {
            "created_at": now(),
            "input_file_id": uploaded["id"],
            "requests_sha256": meta["requests_sha256"],
        },
    )
    result = api(
        "batches",
        key,
        {
            "input_file_id": uploaded["id"],
            "endpoint": cfg["endpoint"],
            "completion_window": cfg["completion_window"],
            "metadata": {
                "run": root.name,
                "stage": str(meta["stage"]),
                "part": folder.name,
                "kind": meta["kind"],
                "input_count": str(meta["count"]),
            },
        },
        "POST",
    )
    save(folder / "submission.json", result)
    print(
        json.dumps(
            {
                "event": "batch_submitted",
                "stage": meta["stage"],
                "requests": meta["count"],
                "kind": meta["kind"],
                "batch_id": result["id"],
            }
        ),
        flush=True,
    )
    return result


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
        ), "Unknown or duplicate batch response ID"
        seen[r["custom_id"]] = r
    parsed = [
        classify(seen.get(item["custom_id"], {}), item, meta["stage"], status)
        for item in index
    ]
    if cfg["cohort"] == "extension":
        for result in parsed:
            if (
                result["status"] != "technical_failure"
                and result["response_model"] != cfg["expected_response_model"]
            ):
                raise ValueError("Unexpected construction model for " + result["pmcid"])
    write_rows(folder / "parsed.jsonl", parsed)
    save(
        folder / "collected.json",
        {
            "batch_id": status["id"],
            "terminal_status": status["status"],
            "count": len(index),
            "counts": dict(Counter(x["status"] for x in parsed)),
            "completed_at": now(),
            "raw_hashes": hashes,
            "parsed_sha256": sha(folder / "parsed.jsonl"),
            "native_request_counts": status.get("request_counts"),
            "native_usage": status.get("usage"),
            "batch_errors": status.get("errors"),
        },
    )
    print(
        json.dumps(
            {
                "event": "batch_collected",
                "part": folder.name,
                "counts": dict(Counter(x["status"] for x in parsed)),
            }
        ),
        flush=True,
    )
