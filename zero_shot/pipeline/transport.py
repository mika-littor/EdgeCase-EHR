"""Batch API transport with receipt reconciliation."""

import json
import re
import time
import urllib.error
import urllib.request

from .common import save


class APIError(RuntimeError):
    def __init__(self, status, detail, provider="OpenAI"):
        self.status = status
        super().__init__(f"{provider} HTTP {status}: {detail}")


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
