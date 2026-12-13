"""Run the manuscript's labeling prompts against a linked, private MIMIC sample."""

from collections import Counter
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import sqlite3
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2]))
from task_labeling.pipeline import icd
from task_labeling.pipeline.sections import diagnoses

MODEL = "gpt-5.4-2026-03-05"
DX_BLOCK = re.compile(
    r"(?ims)^[ \t]*Discharge Diagnos(?:is|es)[ \t]*:[ \t]*(.*?)"
    r"(?=^[ \t]*(?:Discharge Condition|Discharge Disposition|Discharge Instructions|"
    r"Follow[ -]?up(?: Instructions| Appointments)?|Discharge Medications|Medications on Admission|"
    r"Discharge Destination|Discharge Status|Discharge Physical Exam|Brief Hospital Course|"
    r"Disposition|Condition on Discharge|Attending|Completed by)[ \t]*:|\Z)"
)


def entries(note):
    blocks = DX_BLOCK.findall(note)
    lines = []
    for block in blocks:
        subheads = re.sub(
            r"(?im)^\s*(?:primary|principal|secondary|other)(?: discharge)? diagnos(?:is|es)\s*:?\s*(?=\n|$)",
            "",
            block,
        )
        lines.extend(diagnoses("Discharge Diagnosis:\n" + subheads.strip()))
    return list(dict.fromkeys(lines))


def digest_file(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def chat(client, request):
    response = client.chat.completions.create(
        **request, store=False, prompt_cache_retention="in_memory"
    )
    if response.model != MODEL:
        raise ValueError("Returned model differs from the manuscript snapshot")
    return response.choices[0]


def scalar(client, prompt, row, task):
    payload = {
        "model": MODEL,
        "reasoning_effort": "none",
        "max_completion_tokens": 512,
        "messages": [
            {"role": "developer", "content": prompt},
            {"role": "user", "content": row["text"]},
        ],
    }
    allowed = {"0", "1"} if task == "mortality" else {"-1", "0", "1"}
    for _ in range(3):
        ans = chat(client, payload)
        val = (ans.message.content or "").strip()
        if ans.finish_reason == "stop" and val in allowed:
            return int(val)
    raise ValueError("No valid scalar label")


def coding(client, prompts, config, row, number, diagnosis):
    item = {
        "id": f"{row['hadm_id']}_{number}",
        "pmcid": row["hadm_id"],
        "ehr_sha256": sha256(row["text"].encode()).hexdigest(),
        "diagnosis_number": number,
        "diagnosis": diagnosis,
    }
    state = {
        "id": item["id"],
        "input": item,
        "phase": "baseline",
        "round": 1,
        "failures": 0,
        "complete": False,
        "queries": [],
        "observed": [],
        "blocked_queries": [],
        "messages": [
            {"role": "developer", "content": prompts["first"]},
            {"role": "user", "content": diagnosis},
        ],
    }
    while state["round"] <= 20 and state["failures"] <= 2:
        request, _ = icd.request(config, state)
        ans = chat(client, request["body"])
        result = {
            "valid": True,
            "finish_reason": ans.finish_reason,
            "message": ans.message.model_dump(exclude_none=True),
            "response_model": MODEL,
        }
        try:
            icd.apply_turn(
                state, result, {"ehr": row["text"]}, config, prompts["context"]
            )
        except (ValueError, TypeError, KeyError):
            state["failures"] += 1
        if state["complete"]:
            return {
                "codes": [
                    c["icd_code"].replace(".", "")
                    for c in state["selection"]["components"]
                ],
                "first_pass_codes": [
                    c["icd_code"].replace(".", "")
                    for c in state["baseline"]["components"]
                ],
                "confidence": state["selection"]["overall_confidence"],
                "context_pass": state["phase"] == "context",
            }
    raise ValueError("ICD workflow unresolved")


def read_cached(directory, stage):
    """Load archived decisions from the study cache without any inference."""
    path = directory / "results.sqlite"
    if not path.is_file():
        raise ValueError("Archived results.sqlite is required for offline scoring.")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return {
            key: json.loads(value)
            for key, value in db.execute("select key,value from result where stage=?", (stage,))
        }


def execute(db, stage, jobs, workers):
    from openai import APIError

    cached = {
        key: json.loads(v)
        for key, v in db.execute("select key,value from result where stage=?", (stage,))
    }
    errors = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(fn, *args): key
            for key, (fn, args) in jobs.items()
            if key not in cached
        }
        for future in as_completed(futures):
            key = futures[future]
            try:
                val = future.result()
            except Exception as exc:
                errors[(type(exc).__name__, getattr(exc, "status_code", 0))] += 1
                if isinstance(exc, APIError) and getattr(exc, "status_code", None) in (
                    400,
                    401,
                    403,
                    404,
                ):
                    for other in futures:
                        other.cancel()
                    raise SystemExit(
                        f"{stage}: API configuration error, status {exc.status_code}, code {getattr(exc, 'code', None)}"
                    ) from None
                continue
            cached[key] = val
            with db:
                db.execute(
                    "insert into result values(?,?,?)", (stage, key, json.dumps(val))
                )
            if len(cached) % 250 == 0:
                print(stage, len(cached), "/", len(jobs), flush=True)
    print(stage, len(cached), "/", len(jobs), dict(errors), flush=True)
    return cached


def binary(rows, outcomes, task):
    matrix = Counter(
        (
            str(r["reference"][task]),
            str(outcomes.get(r["hadm_id"] + ":" + task, "missing")),
        )
        for r in rows
    )
    groups = {"documented": {"1"} if task == "mortality" else {"-1", "1"}}
    if task != "mortality":
        groups["post_HPI_only"] = {"1"}
    summary = {
        "billed_reference_by_prompt_label": {
            ref: {v: matrix[ref, v] for v in ("-1", "0", "1", "missing")}
            for ref in ("0", "1")
        }
    }
    for name, positives in groups.items():
        labels = ("0", "1") if name == "post_HPI_only" else ("-1", "0", "1")
        tp, fp = (
            sum(matrix[r, p] for p in labels if p in positives) for r in ("1", "0")
        )
        fn, tn = (
            sum(matrix[r, p] for p in labels if p not in positives) for r in ("1", "0")
        )
        summary[name] = metrics(tp, fp, fn, tn)
    return summary


def metrics(tp, fp, fn, tn=None):
    def ratio(a, b):
        return a / b if b else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": tp + fp + fn + (tn or 0),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "specificity": ratio(tn, tn + fp) if tn is not None else None,
    }
