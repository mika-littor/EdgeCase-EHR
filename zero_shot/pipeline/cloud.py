"""Submit and collect the OpenAI and Anthropic forecast batches."""

import json
import os
import re
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .common import emit, load, now, rows, save, sha, write_rows
from .predictions import read_cloud
from .requests import OPENAI_ENDPOINT
from .transport import APIError, api, reconcile_submission

TERMINAL = {"completed", "failed", "expired", "cancelled"}


def claude(path, key, version, payload=None, raw=False):
    base = "https://api.anthropic.com/v1/"
    url = path if raw else base + path
    if raw and not re.fullmatch(
        re.escape(base) + r"messages/batches/[A-Za-z0-9_-]+/results", url
    ):
        raise ValueError("Unexpected Anthropic result endpoint")
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    request = Request(
        url,
        data=body,
        headers={
            "Authorization": "Bearer " + key,
            "anthropic-version": version,
            "Content-Type": "application/json",
            "Accept": "application/jsonl" if raw else "application/json",
        },
    )
    for attempt in range(3 if payload is None else 1):
        try:
            with urlopen(request, timeout=180) as response:
                data = response.read()
                return data if raw else json.loads(data)
        except HTTPError as error:
            try:
                kind = (json.loads(error.read()).get("error") or {}).get("type")
            except (ValueError, AttributeError):
                kind = None
            if (
                payload is None
                and attempt < 2
                and error.code in {408, 429, 500, 502, 503, 504, 529}
            ):
                time.sleep(2**attempt)
                continue
            raise APIError(
                error.code, kind or "request error", provider="Anthropic"
            ) from None
        except (URLError, TimeoutError):
            if payload is not None or attempt == 2:
                raise
            time.sleep(2**attempt)


def upload_openai(path, key):
    boundary = "ZeroShot" + uuid.uuid4().hex
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="forecasts.jsonl"\r\n'
            "Content-Type: application/jsonl\r\n\r\n"
        ).encode()
        + path.read_bytes()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    return api("files", key, body, "POST", "multipart/form-data; boundary=" + boundary)


def submit(root, part, bundle, key):
    path = root / part["file"]
    if sha(path) != part["sha256"]:
        raise ValueError(f"Frozen request file changed: {path.name}")
    folder = path.parent
    receipt_path = folder / "submission.json"
    if receipt_path.exists():
        return True
    is_openai = part["provider"] == "openai"
    intent_file = folder / "submission_attempt.json"
    intent = load(intent_file, {})
    if intent and intent["outcome"] == "unknown_until_receipt":
        if is_openai:
            receipt = reconcile_submission(folder, key, intent["input_file_id"])
            save(intent_file, {"outcome": "receipt_saved", "batch_id": receipt["id"]})
            return True
        raise RuntimeError(
            f"An unknown Anthropic submission needs receipt reconciliation: {folder}"
        )
    upload = None
    if is_openai:
        upload = load(folder / "upload.json")
        if not upload:
            upload = upload_openai(path, key)
            save(folder / "upload.json", upload)
    save(
        intent_file,
        {
            "outcome": "unknown_until_receipt",
            "at": now(),
            "requests_sha256": part["sha256"],
            "input_file_id": upload["id"] if upload else None,
        },
    )
    try:
        if is_openai:
            receipt = api(
                "batches",
                key,
                {
                    "input_file_id": upload["id"],
                    "endpoint": OPENAI_ENDPOINT,
                    "completion_window": bundle["completion_window"],
                    "metadata": {
                        "run": root.name,
                        "task": part["task"],
                        "part": folder.name,
                    },
                },
                "POST",
            )
        else:
            receipt = claude(
                "messages/batches",
                key,
                bundle["anthropic_version"],
                {"requests": list(rows(path))},
            )
    except APIError as error:
        if error.status in {400, 401, 403, 404, 422, 429}:
            rejection = {
                "outcome": "definitively_rejected",
                "http_status": error.status,
                "error": str(error),
                "at": now(),
            }
            save(folder / f"rejected_{time.time_ns()}.json", rejection)
            save(intent_file, rejection)
            if error.status == 429 or (
                is_openai
                and error.status == 400
                and re.search("enqueued|queue|token.*limit", str(error), re.I)
            ):
                return False
        raise
    save(receipt_path, receipt)
    save(intent_file, {"outcome": "receipt_saved", "batch_id": receipt["id"]})
    emit(
        "submitted",
        provider=part["provider"],
        task=part["task"],
        batch_id=receipt["id"],
        requests=part["requests"],
    )
    return True


def collect(root, part, bundle, key, *, read_response=read_cloud):
    request_file = root / part["file"]
    folder = request_file.parent
    receipt = load(folder / "submission.json")
    if not receipt or (folder / "collected.json").exists():
        return
    if part["provider"] == "openai":
        status = api("batches/" + receipt["id"], key)
        if status.get("endpoint") != OPENAI_ENDPOINT or status.get(
            "input_file_id"
        ) != receipt.get("input_file_id"):
            raise ValueError("Unexpected OpenAI Batch endpoint or input file identity")
        ended = status["status"] in TERMINAL
        sources = {
            "output.jsonl": status.get("output_file_id"),
            "errors.jsonl": status.get("error_file_id"),
        }
    else:
        status = claude(
            "messages/batches/" + receipt["id"], key, bundle["anthropic_version"]
        )
        ended = status["processing_status"] == "ended"
        sources = {"output.jsonl": status.get("results_url")}
    if status["id"] != receipt["id"]:
        raise ValueError("The provider returned a different forecast batch.")
    save(folder / "status.json", status)
    if not ended:
        return
    ids = [row["custom_id"] for row in rows(request_file)]
    expected = set(ids)
    received = {}
    digests = {}
    for name, source in sources.items():
        if not source:
            continue
        path = folder / name
        if not path.exists():
            if part["provider"] == "openai":
                body = api(f"files/{source}/content", key)
            else:
                body = claude(source, key, bundle["anthropic_version"], raw=True)
            temporary = path.with_suffix(".download")
            temporary.write_bytes(body)
            os.replace(temporary, path)
        digests[name] = sha(path)
        for raw in rows(path):
            cid = raw["custom_id"]
            if cid not in expected or cid in received:
                raise ValueError(f"Unexpected or duplicate forecast response: {cid}")
            received[cid] = raw
    predictions = [
        dict(read_response(part, cid, received.get(cid)), batch_id=status["id"])
        for cid in ids
    ]
    result = folder / "predictions.jsonl"
    write_rows(result, predictions)
    digests[result.name] = sha(result)
    save(
        folder / "collected.json",
        {
            "batch_id": status["id"],
            "received": len(received),
            "valid": sum(row["valid_output"] for row in predictions),
            "requests_sha256": part["sha256"],
            "sha256": digests,
        },
    )
