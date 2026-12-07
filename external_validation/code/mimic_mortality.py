"""Compare a frozen discharge-note mortality prompt with MIMIC hospital_expire_flag."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import heapq
import json
import os
from pathlib import Path
import sqlite3

from mimic_cohort import HOSP, DISCHARGE, PROMPTS, rows
from mimic_label import MODEL, binary, digest_file, execute, scalar

SEED = "mimic-discharge-mortality-500"
PER_CLASS = 250


def prepare(directory):
    """Select equal-sized deterministic random samples of deaths and live discharges."""
    admissions = {
        r["hadm_id"]: (r["subject_id"], int(r["hospital_expire_flag"]))
        for r in rows(HOSP / "admissions.csv")
        if r["hospital_expire_flag"] in {"0", "1"}
    }
    source = DISCHARGE
    heaps = {0: [], 1: []}
    sample = {}
    eligible = {0: set(), 1: set()}
    csv.field_size_limit(10_000_000)
    for note in rows(source):
        hadm = note["hadm_id"]
        admission = admissions.get(hadm)
        if (
            admission is None
            or admission[0] != note["subject_id"]
            or note["note_type"] != "DS"
            or not note["text"].strip()
        ):
            continue
        label = admission[1]
        eligible[label].add(hadm)
        current = sample.get(hadm)
        heap = heaps[label]
        rank = int.from_bytes(sha256(f"{SEED}|{hadm}".encode()).digest())
        if current is None and len(heap) >= PER_CLASS and (-rank, hadm) <= heap[0]:
            continue
        priority = (note["storetime"], int(note["note_seq"]), note["note_id"])
        if current is not None and priority <= current["priority"]:
            continue
        if current is None:
            if len(heap) >= PER_CLASS:
                _, removed = heapq.heapreplace(heap, (-rank, hadm))
                del sample[removed]
            else:
                heapq.heappush(heap, (-rank, hadm))
        sample[hadm] = dict(
            hadm_id=hadm,
            note_id=note["note_id"],
            text=note["text"],
            priority=priority,
            reference={"mortality": label},
        )
    assert Counter(x["reference"]["mortality"] for x in sample.values()) == {
        0: PER_CLASS,
        1: PER_CLASS,
    }
    target = directory / "cohort.jsonl"
    temp = directory / "cohort.pending"
    with temp.open("w", encoding="utf-8") as f:
        for hadm in sorted(sample):
            row = sample[hadm]
            del row["priority"]
            f.write(json.dumps(row) + "\n")
    temp.replace(target)
    summary = {
        "dataset": "MIMIC-IV and MIMIC-IV-Note v2.2",
        "seed": SEED,
        "endpoint": "hospital_expire_flag",
        "sampling": "Equal strata from eligible linked admissions",
        "eligible": {k: len(v) for k, v in eligible.items()},
        "cohort_size": len(sample),
        "deaths": PER_CLASS,
        "live_discharges": PER_CLASS,
    }
    (directory / "cohort_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def run(directory, prompt_path, workers, project):
    from mimic_diagnoses import wilson
    from openai import OpenAI

    cohort = directory / "cohort.jsonl"
    prompt = prompt_path.read_text(encoding="utf-8")
    with cohort.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    assert len(records) == len({r["hadm_id"] for r in records}) == 500
    manifest = {
        "model": MODEL,
        "reasoning_effort": "none",
        "prompt_sha256": digest_file(prompt_path),
        "cohort_sha256": digest_file(cohort),
    }
    manifest_path = directory / "run_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Cohort or prompt changed")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    key = os.environ["OPENAI_API_KEY"]
    client = OpenAI(
        api_key=key,
        project=project,
        base_url="https://api.openai.com/v1",
        timeout=90,
        max_retries=3,
    )
    db = sqlite3.connect(directory / "results.sqlite")
    db.execute(
        "create table if not exists result(stage text,key text,value text,primary key(stage,key))"
    )
    jobs = {
        r["hadm_id"] + ":mortality": (scalar, (client, prompt, r, "mortality"))
        for r in records
    }
    results = execute(db, "mortality", jobs, 16 if workers is None else workers)
    summary = binary(records, results, "mortality")
    summary["completed"] = len(results)
    summary["planned"] = len(jobs)
    counts = summary["documented"]
    counts["sensitivity_95_wilson"] = wilson(counts["tp"], counts["tp"] + counts["fn"])
    counts["specificity_95_wilson"] = wilson(counts["tn"], counts["tn"] + counts["fp"])
    summary["accuracy_in_balanced_sample"] = (
        (counts["tp"] + counts["tn"]) / counts["n"] if counts["n"] else None
    )
    (directory / "mortality_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)

    if len(results) != len(jobs):
        raise SystemExit("Incomplete mortality run. Resume to collect missing labels.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--directory", type=Path, default=Path("mortality500"))
    parser.add_argument("--prompt", type=Path, default=PROMPTS / "mortality.txt")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--project")
    args = parser.parse_args()
    os.umask(0o077)
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args.directory)
    else:
        run(args.directory, args.prompt, args.workers, args.project)
