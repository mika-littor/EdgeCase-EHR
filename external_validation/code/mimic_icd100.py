"""Compare the manuscript's index-assisted coding with 100 MIMIC billed diagnoses."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import heapq
import json
import os
from pathlib import Path
import re
import sqlite3

from openai import OpenAI
from mimic_cohort import HOSP, DISCHARGE, PROMPTS, rows
from mimic_diagnoses import wilson, write
from mimic_label import MODEL, coding, digest_file, entries, execute

GROUPS = {
    "I10": ("Essential hypertension", r"\b(?:hypertension|htn|high blood pressure)\b"),
    "I21": (
        "Acute myocardial infarction",
        r"\b(?:myocardial infarct(?:ion)?|(?:n?stemi)|non[- ]st[- ]elevation mi|st[- ]elevation mi|(?:acute|type [12]|type ii) mi)\b",
    ),
    "K35": ("Acute appendicitis", r"\bappendicitis\b"),
    "E11": (
        "Type 2 diabetes mellitus",
        r"\b(?:type (?:2|ii) (?:diabetes|dm)|(?:t2dm|dm2|niddm)|dm (?:ii|2))\b",
    ),
    "I48": (
        "Atrial fibrillation or flutter",
        r"\b(?:atrial fibrillation|atrial flutter|a[- ]?fib|a[- ]?flutter|afib)\b",
    ),
    "N18": (
        "Chronic kidney disease",
        r"\b(?:chronic (?:kidney|renal) (?:disease|failure|insufficiency)|ckd|esrd|es(k|r)d|end[- ]stage (?:kidney|renal) disease)\b",
    ),
    "I50": (
        "Heart failure",
        r"\b(?:heart failure|chf|hfref|hfpef|congestive cardiomyopathy)\b",
    ),
    "N17": (
        "Acute kidney injury",
        r"\b(?:aki|acute (?:on chronic )?(?:renal|kidney) (?:injury|failure)|acute tubular necrosis|atn)\b",
    ),
    "J44": (
        "Chronic obstructive pulmonary disease",
        r"\b(?:copd|chronic obstructive pulmonary disease|chronic obstructive lung disease)\b",
    ),
    "E78": (
        "Lipoprotein disorders",
        r"\b(?:hyperlipid[ae]mia|dyslipid[ae]mia|hypercholesterol[ae]mia|hypertriglycerid[ae]mia|hld)\b",
    ),
}
PER_GROUP = 10
POOL = 60
SEED = "index-icd10-mimic100-v1"
UNCERTAIN = re.compile(
    r"\b(?:history of|hx of|remote|prior|suspect(?:ed)?|possible|rule out|r/o|without evidence of|no evidence of)\b",
    re.I,
)
OTHER_HYPERTENSION = re.compile(
    r"\b(?:pulmonary|portal|secondary|renovascular|intracranial|gestational|ocular|intraocular|intracardiac|accelerated pulmonary) (?:hypertension|htn)\b",
    re.I,
)
INLINE_ICD = re.compile(r"\b[A-Z][0-9]{2}\.[0-9A-Z]{1,4}\b")


def billing_sets():
    subjects = {r["hadm_id"]: r["subject_id"] for r in rows(HOSP / "admissions.csv")}
    codes = defaultdict(set)
    non_icd10 = set()
    for r in rows(HOSP / "diagnoses_icd.csv"):
        hadm = r["hadm_id"]
        assert subjects[hadm] == r["subject_id"]
        if r["icd_version"] == "10":
            code = r["icd_code"].strip().upper().replace(".", "")
            if code:
                codes[hadm].add(code)
        else:
            non_icd10.add(hadm)
    return subjects, {k: v for k, v in codes.items() if k not in non_icd10}


def diagnosis_line(lines, category, matchers):
    for number, line in enumerate(lines, 1):
        if (
            len(line) > 220
            or UNCERTAIN.search(line)
            or INLINE_ICD.search(line)
            or not matchers[category].search(line)
        ):
            continue
        if category == "I10" and OTHER_HYPERTENSION.search(line):
            continue
        if any(m.search(line) for group, m in matchers.items() if group != category):
            continue
        return number, line
    return None


def prepare(directory):
    subjects, billed = billing_sets()
    pools = {c: {} for c in GROUPS}
    heaps = {c: [] for c in GROUPS}
    observed = set()
    eligible_by_billing = Counter()
    eligible_by_text = {c: set() for c in GROUPS}
    matchers = {
        c: re.compile(description[1], re.I) for c, description in GROUPS.items()
    }
    targets = {}
    for hadm, codes in billed.items():
        categories = defaultdict(list)
        for code in codes:
            group = code[:3]
            if group in GROUPS:
                categories[group].append(code)
        matches = {
            group: values[0] for group, values in categories.items() if len(values) == 1
        }
        if matches:
            targets[hadm] = matches
    source = DISCHARGE
    csv.field_size_limit(10_000_000)
    for r in rows(source):
        hadm = r["hadm_id"]
        if (
            hadm not in targets
            or r["subject_id"] != subjects[hadm]
            or r["note_type"] != "DS"
            or not r["text"].strip()
        ):
            continue
        if hadm not in observed:
            eligible_by_billing.update(targets[hadm].keys())
            observed.add(hadm)
        lines = entries(r["text"])
        if not lines:
            continue
        priority = (r["storetime"], int(r["note_seq"]), r["note_id"])
        for category, code in targets[hadm].items():
            rank = -int.from_bytes(
                sha256(f"{SEED}|{category}|{hadm}".encode()).digest()
            )
            found = diagnosis_line(lines, category, matchers)
            if found is None:
                continue
            display = code[:3] + ("." + code[3:] if len(code) > 3 else "")
            if re.search(r"(?i)\b" + re.escape(display) + r"\b", r["text"]) or (
                len(code) > 3
                and re.search(r"(?i)\b" + re.escape(code) + r"\b", r["text"])
            ):
                continue
            eligible_by_text[category].add(hadm)
            heap, pool = heaps[category], pools[category]
            if hadm in pool and priority <= pool[hadm][0]:
                continue
            if hadm not in pool:
                if len(heap) == POOL:
                    if (rank, hadm) <= heap[0]:
                        continue
                    _, removed = heapq.heapreplace(heap, (rank, hadm))
                    del pool[removed]
                else:
                    heapq.heappush(heap, (rank, hadm))
            number, line = found
            pool[hadm] = (
                priority,
                {
                    "hadm_id": hadm,
                    "subject_id": r["subject_id"],
                    "note_id": r["note_id"],
                    "text": r["text"],
                    "diagnosis_number": number,
                    "diagnosis": line,
                    "category": category,
                    "billed_target": code,
                    "billed_admission_codes": sorted(billed[hadm]),
                },
            )
    sample = []
    patients = set()
    for category in sorted(GROUPS, key=lambda c: len(eligible_by_text[c])):
        selected = 0
        for _, hadm in sorted(heaps[category], reverse=True):
            _, entry = pools[category][hadm]
            if entry["subject_id"] in patients:
                continue
            patients.add(entry["subject_id"])
            sample.append(entry)
            selected += 1
            if selected == PER_GROUP:
                break
        if selected != PER_GROUP:
            raise ValueError(f"Insufficient eligible cases for {category}")
    assert len(sample) == len({r["hadm_id"] for r in sample}) == len(patients) == 100
    target = directory / "cohort.jsonl"
    temporary = target.with_suffix(".pending")
    with temporary.open("w", encoding="utf-8") as f:
        for row in sorted(sample, key=lambda r: (r["category"], r["hadm_id"])):
            f.write(json.dumps(row) + "\n")
    temporary.replace(target)
    summary = {
        "dataset": "MIMIC-IV and MIMIC-IV-Note v2.2",
        "seed": SEED,
        "sample": len(sample),
        "unique_patients": len(patients),
        "cohort_sha256": digest_file(target),
        "groups": {
            c: {
                "name": GROUPS[c][0],
                "billed_eligible": eligible_by_billing[c],
                "matching_explicit_entry_eligible": len(eligible_by_text[c]),
                "sample_size": PER_GROUP,
            }
            for c in GROUPS
        },
    }
    write(directory / "cohort_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def score(sample, outputs):
    groups = defaultdict(Counter)
    for r in sample:
        category = r["category"]
        reference = r["billed_target"]
        coded = outputs.get(r["hadm_id"], {})
        codes = set(coded.get("codes", []))
        first = set(coded.get("first_pass_codes", []))
        verified = set(r["billed_admission_codes"])
        for key in ("all", category):
            c = groups[key]
            c.update(
                {
                    "targets": 1,
                    "completed": bool(coded),
                    "exact_target_hit": reference in codes,
                    "exact_single_code": codes == {reference},
                    "category_hit": any(x[:3] == category for x in codes),
                    "first_pass_exact_hit": reference in first,
                    "context_pass": coded.get("context_pass", False),
                    "context_resolved_exact": coded.get("context_pass", False)
                    and reference not in first
                    and reference in codes,
                    "context_lost_exact": coded.get("context_pass", False)
                    and reference in first
                    and reference not in codes,
                    "extra_billed_codes": len((codes - {reference}) & verified),
                    "predicted_codes_absent_from_admission_billing": len(
                        codes - verified
                    ),
                }
            )
    return {
        g: {
            **c,
            "exact_target_rate": c["exact_target_hit"] / c["targets"],
            "category_rate": c["category_hit"] / c["targets"],
            "exact_target_95_wilson": wilson(c["exact_target_hit"], c["targets"]),
            "category_95_wilson": wilson(c["category_hit"], c["targets"]),
        }
        for g, c in groups.items()
    }


def run(directory, prompts, index, workers):
    path = directory / "cohort.jsonl"
    cohort = json.loads((directory / "cohort_summary.json").read_bytes())
    assert digest_file(path) == cohort["cohort_sha256"]
    with path.open(encoding="utf-8") as f:
        sample = list(map(json.loads, f))
    files = {"first": prompts / "icd_1.txt", "context": prompts / "icd_2.txt"}
    manifest = {
        "model": MODEL,
        "reasoning_effort": "none",
        "cohort_sha256": cohort["cohort_sha256"],
        "prompt_sha256": {name: digest_file(p) for name, p in files.items()},
        "index_sha256": digest_file(index),
    }
    stamp = directory / "run_manifest.json"
    if stamp.exists() and json.loads(stamp.read_bytes()) != manifest:
        raise ValueError("Inputs, index, or prompts changed")
    write(stamp, manifest)
    instructions = {name: p.read_text(encoding="utf-8") for name, p in files.items()}
    config = {
        "pinned_model": MODEL,
        "reason": "none",
        "icd_max_completion_tokens": 5000,
        "index_candidates_per_query": 10,
        "icd_database": str(index),
        "icd_database_sha256": manifest["index_sha256"],
    }
    key = os.environ["OPENAI_API_KEY"]
    with OpenAI(
        api_key=key, base_url="https://api.openai.com/v1", timeout=95, max_retries=3
    ) as client:
        with sqlite3.connect(directory / "results.sqlite") as db:
            db.execute(
                "create table if not exists result(stage text,key text,value text,primary key(stage,key))"
            )
            # Pass only fields used by the coding pipeline. Keep all reference codes in the scoring path.
            jobs = {
                r["hadm_id"]: (
                    coding,
                    (
                        client,
                        instructions,
                        config,
                        {"hadm_id": r["hadm_id"], "text": r["text"]},
                        r["diagnosis_number"],
                        r["diagnosis"],
                    ),
                )
                for r in sample
            }
            coded = execute(db, "coding", jobs, workers)
    result = score(sample, coded)
    with sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True) as db:
        available = {
            code.replace(".", "")
            for (code,) in db.execute("SELECT code FROM icd_terms")
        }
    indexed = [row for row in sample if row["billed_target"] in available]
    result["available_targets"] = score(indexed, coded).get("all", {"targets": 0})
    write(directory / "mimic_icd100_results.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if len(coded) != 100:
        raise SystemExit("Run incomplete")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "run"))
    p.add_argument("--directory", type=Path, default=Path("icd100"))
    p.add_argument("--prompts", type=Path, default=PROMPTS)
    p.add_argument("--index", type=Path)
    p.add_argument("--workers", type=int, default=22)
    args = p.parse_args()
    os.umask(0o077)
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args.directory)
    else:
        if args.index is None:
            p.error("--index is required for inference")
        run(args.directory, args.prompts, args.index, args.workers)
