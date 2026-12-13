"""Validate five discharge-summary labeling prompts against MIMIC-IV ICD-10-CM codes."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import heapq
import json
import math
import os
from pathlib import Path
import sqlite3

from openai import OpenAI
from mimic_cohort import HOSP, DISCHARGE, PROMPTS, phenotypes, rows
from mimic_label import MODEL, binary, digest_file, execute, scalar

TASKS = ("sepsis", "aki", "ahf", "ali", "alf")
SEED = "mimic-billed-diagnoses-500-v1"
SIZE = 500
ICD_PROXIES = {
    "sepsis": "A40*, A41*, R65.2*, P36*, A02.1, A22.7, A26.7, A32.7, A42.7, A54.86, B37.7, O03.37, O03.87, O04.87, O07.37, O08.82, O85, O86.04, T81.44XA, T81.12XA",
    "aki": "N17*",
    "ahf": "I50.21, I50.23, I50.31, I50.33, I50.41, I50.43, I50.811, I50.813",
    "ali": "J80",
    "alf": "K72.0*, K91.82",
}
NARROW_PROXIES = {"sepsis": "A41*, R65.2* (including R65.21)", "alf": "K72.0*"}


def narrow_phenotypes(codes):
    return {
        "sepsis": int(any(code.startswith(("A41", "R652")) for code in codes)),
        "alf": int(any(code.startswith("K720") for code in codes)),
    }


def billing_references(tasks, matcher):
    subjects = {r["hadm_id"]: r["subject_id"] for r in rows(HOSP / "admissions.csv")}
    masks = {}
    with_icd9 = set()
    code_masks = {}
    for r in rows(HOSP / "diagnoses_icd.csv"):
        hadm = r["hadm_id"]
        assert subjects[hadm] == r["subject_id"]
        if r["icd_version"] != "10":
            with_icd9.add(hadm)
            continue
        code = r["icd_code"].strip().replace(".", "").upper()
        if code not in code_masks:
            match = matcher({code})
            code_masks[code] = sum(match[task] << i for i, task in enumerate(tasks))
        masks[hadm] = masks.get(hadm, 0) | code_masks[code]
    return subjects, {
        hadm: mask for hadm, mask in masks.items() if hadm not in with_icd9
    }


def prepare(directory, proxies, matcher):
    tasks = tuple(proxies)
    subjects, masks = billing_references(tasks, matcher)
    source = DISCHARGE
    buckets = [(task, value) for task in tasks for value in (0, 1)]
    heaps = {bucket: [] for bucket in buckets}
    samples = {bucket: {} for bucket in buckets}
    counts = Counter()
    seen = set()
    csv.field_size_limit(10_000_000)
    for note in rows(source):
        hadm = note["hadm_id"]
        if (
            hadm not in masks
            or subjects[hadm] != note["subject_id"]
            or note["note_type"] != "DS"
            or not note["text"].strip()
        ):
            continue
        priority = (note["storetime"], int(note["note_seq"]), note["note_id"])
        for bit, task in enumerate(tasks):
            value = (masks[hadm] >> bit) & 1
            bucket = task, value
            heap, sample = heaps[bucket], samples[bucket]
            if hadm not in seen:
                counts[bucket] += 1
            previous = sample.get(hadm)
            if previous is not None:
                if priority > previous[0]:
                    sample[hadm] = priority, note
                continue
            rank = -int.from_bytes(sha256(f"{SEED}|{task}|{hadm}".encode()).digest())
            maximum = SIZE if value == 0 else SIZE // 2
            if len(heap) == maximum:
                if (rank, hadm) <= heap[0]:
                    continue
                _, removed = heapq.heapreplace(heap, (rank, hadm))
                del sample[removed]
            else:
                heapq.heappush(heap, (rank, hadm))
            sample[hadm] = priority, note
        seen.add(hadm)

    index = {
        "sample_size_per_task": SIZE,
        "dataset": "MIMIC-IV and MIMIC-IV-Note v2.2",
        "seed": SEED,
        "eligibility": "Admissions linked to a nonempty DS with ICD-10-CM billing only",
        "sample_design": "Up to 250 billed positives and enough billed negatives to reach 500 for each task",
        "tasks": {},
    }
    for task in tasks:
        assert counts[task, 0] + counts[task, 1] == len(seen)
        positive = samples[task, 1]
        negatives = sorted(heaps[task, 0], reverse=True)[: SIZE - len(positive)]
        assert (
            len(positive) == min(counts[task, 1], SIZE // 2)
            and len(positive) + len(negatives) == SIZE
        )
        selected = {hadm: (1, note) for hadm, (_, note) in positive.items()}
        selected.update({hadm: (0, samples[task, 0][hadm][1]) for _, hadm in negatives})
        path = directory / f"{task}.jsonl"
        pending = path.with_suffix(".pending")
        with pending.open("w", encoding="utf-8") as f:
            for hadm, (value, note) in sorted(selected.items()):
                f.write(
                    json.dumps(
                        {
                            "hadm_id": hadm,
                            "note_id": note["note_id"],
                            "text": note["text"],
                            "reference": {task: value},
                        }
                    )
                    + "\n"
                )
        pending.replace(path)
        index["tasks"][task] = {
            "eligible_code_positive": counts[task, 1],
            "eligible_code_negative": counts[task, 0],
            "sample_code_positive": len(positive),
            "sample_code_negative": len(negatives),
            "billed_icd10cm_proxy": proxies[task],
            "sample_sha256": digest_file(path),
        }
    write(directory / "cohort_summary.json", index)
    print(json.dumps(index, indent=2), flush=True)


def write(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def wilson(success, total):
    if not total:
        return None
    z = 1.95996398454
    p = success / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return [max(0, center - half), min(1, center + half)]


def reuse_labels(previous, manifest, frozen, db):
    earlier = json.loads((previous / "run_manifest.json").read_bytes())
    if (earlier["model"], earlier["reasoning_effort"]) != (
        manifest["model"],
        manifest["reasoning_effort"],
    ):
        raise ValueError("Previous model settings differ")
    with sqlite3.connect(previous / "results.sqlite") as source:
        cached = dict(
            source.execute("select key,value from result where stage='diagnoses'")
        )
    copied = Counter()
    with db:
        for task, (cases, _, _) in frozen.items():
            old_path = previous / f"{task}.jsonl"
            assert earlier["prompts_sha256"][task] == manifest["prompts_sha256"][task]
            assert digest_file(old_path) == earlier["cohorts_sha256"][task]
            with old_path.open(encoding="utf-8") as f:
                by_admission = {r["hadm_id"]: r for r in map(json.loads, f)}
            for row in cases:
                admission = row["hadm_id"]
                key = admission + ":" + task
                earlier_row = by_admission.get(admission)
                if key in cached and earlier_row and earlier_row["text"] == row["text"]:
                    db.execute(
                        "insert or ignore into result values(?,?,?)",
                        ("diagnoses", key, cached[key]),
                    )
                    copied[task] += 1
    print(
        "Overlapping summaries with verified identical text, prompt, and model:",
        dict(copied),
        flush=True,
    )
    return dict(copied)


def run(directory, prompts, workers, previous=None):
    index = json.loads((directory / "cohort_summary.json").read_bytes())["tasks"]
    frozen = {}
    for task in index:
        path = directory / f"{task}.jsonl"
        prompt_path = prompts / f"{task}.txt"
        # This separate validation predates the benchmark R.4 revision.
        if task == "sepsis" and prompts == PROMPTS:
            prompt_path = Path(__file__).resolve().parents[1] / "prompts/sepsis.txt"
        assert digest_file(path) == index[task]["sample_sha256"]
        with path.open(encoding="utf-8") as f:
            cases = [json.loads(line) for line in f]
        assert len(cases) == len({r["hadm_id"] for r in cases}) == SIZE
        assert (
            sum(r["reference"][task] for r in cases)
            == index[task]["sample_code_positive"]
        )
        frozen[task] = (
            cases,
            prompt_path.read_text(encoding="utf-8"),
            digest_file(prompt_path),
        )
    manifest = {
        "model": MODEL,
        "reasoning_effort": "none",
        "prompts_sha256": {task: frozen[task][2] for task in index},
        "cohorts_sha256": {task: index[task]["sample_sha256"] for task in index},
    }
    manifest_path = directory / "run_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_bytes()) != manifest:
        raise SystemExit("The frozen cohort or prompts differ from the existing run")
    write(manifest_path, manifest)
    key = os.environ["OPENAI_API_KEY"]
    with OpenAI(
        api_key=key, base_url="https://api.openai.com/v1", timeout=95, max_retries=3
    ) as client:
        db = sqlite3.connect(directory / "results.sqlite")
        db.execute(
            "create table if not exists result(stage text,key text,value text,primary key(stage,key))"
        )
        if previous is not None:
            write(
                directory / "overlap.json", reuse_labels(previous, manifest, frozen, db)
            )
        jobs = {
            r["hadm_id"] + ":" + task: (scalar, (client, prompt, r, task))
            for task, (cases, prompt, _) in frozen.items()
            for r in cases
        }
        predictions = execute(db, "diagnoses", jobs, workers)
    results = {}
    for task, (cases, _, _) in frozen.items():
        # Billing establishes a coded diagnosis for the admission. It cannot score its onset.
        result = binary(cases, predictions, task)
        result.pop("post_HPI_only")
        m = result["documented"]
        m["sensitivity_95_wilson"] = wilson(m["tp"], m["tp"] + m["fn"])
        m["specificity_95_wilson"] = wilson(m["tn"], m["tn"] + m["fp"])
        m["balanced_accuracy"] = (
            (m["recall"] + m["specificity"]) / 2
            if m["recall"] is not None and m["specificity"] is not None
            else None
        )
        results[task] = result
    write(directory / "diagnosis_summary.json", results)
    print(json.dumps(results, indent=2), flush=True)
    if len(predictions) != len(jobs):
        raise SystemExit("Incomplete run. Repeat the run to recover missing labels.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--directory", type=Path, default=Path("diagnoses500"))
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--narrow", action="store_true")
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(
            args.directory,
            NARROW_PROXIES
            if args.narrow
            else {t: ICD_PROXIES[t] for t in ("sepsis", "ahf")},
            narrow_phenotypes if args.narrow else phenotypes,
        )
    else:
        run(args.directory, args.prompts, args.workers, args.reuse)
