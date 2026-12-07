"""Publish task labels, coding evidence, provenance, and unresolved identities."""

import csv
import json
import re
from collections import Counter, defaultdict

from . import batch, icd, scalars
from .common import load, now, save, sha, write_rows
from .inputs import ORGAN_TASKS, SCALAR_TASKS
from .scalar_parsers import ORGAN

COLUMNS = {
    "mortality": "in_hospital_mortality",
    "surgery": "operating_room_surgery",
    "pod": "postoperative_day_of_discharge",
    "sepsis": "sepsis",
    **{key.lower(): column for key, column in ORGAN.items()},
}
IDENTITY = (
    "pmcid",
    "case_report_title",
    "case_report",
    "ehr",
    "ehr_sha256",
    "source_sha256",
)


def pooled_organ(values):
    return 1 if 1 in values else 0 if all(value == 0 for value in values) else -1


def icd_category(code):
    category = code.strip().upper()[:3]
    if not re.fullmatch(r"[A-Z][0-9][A-Z0-9]", category):
        raise ValueError(f"Invalid ICD-10-CM category: {category}")
    return category


def label_columns(task):
    if task == "organ":
        return (*ORGAN.values(), "pooled_acute_organ_failure")
    if task == "text":
        return ("textual_discharge_diagnoses",)
    if task == "icd":
        return (
            "textual_discharge_diagnoses",
            "icd_10_cm_codes",
            "icd_10_cm_categories",
            "icd_10_cm_codes_medium_or_high",
        )
    return (COLUMNS[task],)


def scoped_labels(cfg, notes, items, shards, coded):
    by_case = defaultdict(list)
    for item in items:
        by_case[item["pmcid"]].append(item)
    scalar, history, pending, _ = scalars.outcomes(shards)
    labels, statuses, provenance = [], [], []
    labels_by_task = Counter()
    for note in notes:
        pmcid = note["pmcid"]
        record = {
            "pmcid": pmcid,
            "case_report_title": note["article_title"],
            "case_report": note["case_report"],
            "ehr": note["ehr"],
            "ehr_sha256": note["ehr_sha256"],
            "source_sha256": note["source_sha256"],
        }
        outcome, refs = {}, {}
        for task in cfg["tasks"]:
            if task in SCALAR_TASKS:
                cid = scalars.task_id(task, pmcid)
                value = scalar.get(cid)
                surgery = scalar.get(scalars.task_id("surgery", pmcid), {})
                if task == "pod" and surgery.get("valid") and surgery["value"] == 0:
                    outcome[task] = "not_applicable"
                    record[COLUMNS[task]] = None
                elif value and value["valid"]:
                    if task == "pod" and (
                        not surgery.get("valid") or surgery["value"] != 1
                    ):
                        raise ValueError(
                            f"POD result lacks a verified surgery-positive label: {pmcid}"
                        )
                    if value["ehr_sha256"] != note["ehr_sha256"]:
                        raise ValueError(
                            f"Scalar label references a different corrected EHR: {cid}"
                        )
                    outcome[task] = "valid"
                    refs[task] = {
                        key: value[key]
                        for key in (
                            "batch_id",
                            "response_model",
                            "part",
                            "input_sha256",
                        )
                    }
                    if task == "organ":
                        record.update(
                            {
                                column: value["value"][key]
                                for key, column in ORGAN.items()
                            }
                        )
                        record["pooled_acute_organ_failure"] = pooled_organ(
                            value["value"].values()
                        )
                    else:
                        record[COLUMNS[task]] = value["value"]
                elif (
                    value
                    and cid not in pending
                    and (
                        not value["retryable"]
                        or len(history[cid]) > cfg["max_recovery_attempts"]
                    )
                ):
                    outcome[task] = "needs_attention"
                else:
                    outcome[task] = "pending"
            else:
                diagnoses = by_case[pmcid]
                record["textual_discharge_diagnoses"] = [
                    item["diagnosis"] for item in diagnoses
                ]
                if task == "text":
                    outcome[task] = "valid"
                else:
                    states = [coded.get(item["id"], {}) for item in diagnoses]
                    refs["icd"] = [item["id"] for item in diagnoses]
                    if any(state.get("attention") for state in states):
                        outcome[task] = "needs_attention"
                    elif all(state.get("complete") for state in states):
                        for item, state in zip(diagnoses, states):
                            if (
                                item != state["input"]
                                or item["ehr_sha256"] != note["ehr_sha256"]
                            ):
                                raise ValueError(
                                    f"ICD result references a different corrected EHR: {pmcid}"
                                )
                        selections = [state["selection"] for state in states]
                        codes = sorted(
                            {
                                part["icd_code"]
                                for selected in selections
                                for part in selected["components"]
                            }
                        )
                        record["icd_10_cm_codes"] = codes
                        record["icd_10_cm_categories"] = sorted(
                            {icd_category(code) for code in codes}
                        )
                        record["icd_10_cm_codes_medium_or_high"] = sorted(
                            {
                                part["icd_code"]
                                for selected in selections
                                if selected["overall_confidence"] != "low"
                                for part in selected["components"]
                            }
                        )
                        outcome[task] = "valid"
                    else:
                        outcome[task] = "pending"
        if all(column in record for column in ORGAN.values()):
            record["pooled_acute_organ_failure"] = pooled_organ(
                [record[c] for c in ORGAN.values()]
            )
        ready = set(outcome.values()) <= {"valid", "not_applicable"}
        labels_by_task.update((task, state) for task, state in outcome.items())
        statuses.append(
            {
                "pmcid": pmcid,
                "ehr_sha256": note["ehr_sha256"],
                "complete": ready,
                "tasks": outcome,
            }
        )
        provenance.append(
            {
                "pmcid": pmcid,
                "ehr_sha256": note["ehr_sha256"],
                "source_sha256": note["source_sha256"],
                "labels": refs,
            }
        )
        if ready:
            labels.append(record)
    return labels, statuses, provenance, labels_by_task


def publish(root, cfg, notes, items):
    dest = root / "dataset"
    dest.mkdir(exist_ok=True)
    shards = batch.manifests(root)
    coded = {}
    for _, group in icd.groups(root):
        for state in group["diagnoses"]:
            if state["id"] in coded:
                raise ValueError(f"Duplicate ICD diagnosis result: {state['id']}")
            coded[state["id"]] = state
    labels, statuses, provenance, labels_by_task = scoped_labels(
        cfg, notes, items, shards, coded
    )
    waiting = sum(not (folder / "collected.json").exists() for folder, _ in shards)
    complete = len(labels) == len(notes) and not waiting
    summary = {
        "updated_at": now(),
        "complete": complete,
        "records": len(labels),
        "input_records": len(notes),
        "selected_tasks": cfg["tasks"],
        "pending_batches": waiting,
        "state": (
            "complete" if complete else "running" if waiting else "requires_attention"
        ),
        "task_counts": {
            task: {
                state: n for (name, state), n in labels_by_task.items() if name == task
            }
            for task in cfg["tasks"]
        },
    }
    write_rows(dest / "task_labels.jsonl", labels)
    write_rows(dest / "case_statuses.jsonl", statuses)
    write_rows(dest / "label_provenance.jsonl", provenance)
    # Keep full per-turn conversations in the state files and batch artifacts.
    write_rows(
        dest / "icd_diagnosis_results.jsonl",
        (
            {key: value for key, value in state.items() if key != "messages"}
            for state in coded.values()
        ),
    )
    fields = list(
        dict.fromkeys(
            [
                *IDENTITY,
                *(name for task in cfg["tasks"] for name in label_columns(task)),
                *(
                    ["pooled_acute_organ_failure"]
                    if set(ORGAN_TASKS) <= set(cfg["tasks"])
                    else []
                ),
            ]
        )
    )
    csv_target = dest / "cohort_labels.csv"
    temporary = csv_target.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for record in labels:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                        if isinstance(value, list)
                        else (
                            "None" if key == COLUMNS["pod"] and value is None else value
                        )
                    )
                    for key, value in record.items()
                }
            )
    temporary.replace(csv_target)
    if complete:
        for folder, manifest in shards:
            batch.check_shard(folder, manifest)
            for relative, expected in load(folder / "collected.json")["sha256"].items():
                if sha(folder / relative) != expected:
                    raise ValueError(
                        f"An archived label response changed: {folder.name}/{relative}"
                    )
        save(
            dest / "completion_audit.json",
            {"checks_passed": True, "complete": True, "records": len(labels)},
        )
    save(root / "status.json", summary)
    save(
        dest / "dataset_manifest.json",
        summary
        | {
            "primary_dataset": "task_labels.jsonl",
            "icd_database_sha256": cfg["icd_database_sha256"],
            "source_jsonl_sha256": cfg["source_jsonl_sha256"],
            "sha256": {
                p.name: sha(p)
                for p in sorted(dest.iterdir())
                if p.is_file() and p.name != "dataset_manifest.json"
            },
        },
    )
    return summary


def already_complete(root):
    dest = root / "dataset"
    manifest = load(dest / "dataset_manifest.json", {})
    if not manifest.get("complete"):
        return False
    if any(
        sha(dest / name) != expected for name, expected in manifest["sha256"].items()
    ):
        raise ValueError("A completed label export changed.")
    return True
