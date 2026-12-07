"""Freeze corrected EHRs, diagnosis items, prompts, and terminology-index identity."""

import re
import shutil
from pathlib import Path

from .common import load, rows, save, sha, text_sha, write_rows
from .sections import diagnoses
from .scalar_parsers import ORGAN

PROJECT = Path(__file__).resolve().parents[1]
ORGAN_TASKS = tuple(key.lower() for key in ORGAN)
SCALAR_TASKS = ("mortality", "surgery", "sepsis", *ORGAN_TASKS, "organ", "pod")
TASKS = (*SCALAR_TASKS, "text", "icd")
PRESETS = ("parent", "extension")


def selected_tasks(tasks):
    expanded = set(tasks or TASKS)
    if "organ" in expanded:
        expanded.remove("organ")
        expanded.update(ORGAN_TASKS)
    if "pod" in expanded:
        expanded.add("surgery")
    return [task for task in TASKS if task in expanded]


def source_file(path):
    if not path.is_dir():
        return path
    if (path / "manifest.json").is_file() and not (
        path / "dataset_manifest.json"
    ).exists():
        manifest = load(path / "manifest.json")
        target = path / "curated_ehrs.jsonl"
        if not target.is_file() or sha(target) != manifest.get("sha256"):
            raise ValueError(
                "Standardized corrected-note export failed its hash check."
            )
        return target
    manifest = load(path / "dataset_manifest.json", {})
    audit = load(path / "completion_audit.json", {})
    if not manifest.get("complete") or not audit.get("checks_passed"):
        raise ValueError("The error-pipeline dataset must have a completed audit.")
    for name in ("curated_ehrs.jsonl", "completion_audit.json"):
        if not (path / name).is_file() or sha(path / name) != manifest["sha256"].get(
            name
        ):
            raise ValueError(f"Error-pipeline dataset hash mismatch for {name}.")
    return path / "curated_ehrs.jsonl"


def freeze(root, source, tasks, preset, database):
    source = source_file(source)
    if not source.is_file():
        raise ValueError(f"Corrected note JSONL does not exist: {source}")
    source_hash = sha(source)
    tasks = selected_tasks(tasks)
    if (root / "frozen_manifest.json").exists():
        cfg, _, _ = verify(root)
        if (
            cfg["source_jsonl_sha256"],
            selected_tasks(cfg["tasks"]),
            cfg["preset"],
        ) != (
            source_hash,
            tasks,
            preset,
        ):
            raise ValueError(
                "This run directory is already frozen for a different input, task list, or preset."
            )
        if database is not None and str(database) != cfg.get("icd_database"):
            raise ValueError("This run is already frozen with a different index.")
        return
    if (root / "config.json").exists():
        raise ValueError("Choose a fresh run directory with no existing config.json.")
    if "icd" in tasks and (database is None or not database.is_file()):
        raise ValueError(
            "ICD requires --icd-db with a local simplified iMAGIC SQLite index."
        )

    notes, items = [], []
    seen = set()
    for record in rows(source):
        pmcid = record.get("pmcid")
        if (
            not isinstance(pmcid, str)
            or not re.fullmatch(r"PMC[0-9]+", pmcid)
            or pmcid in seen
        ):
            raise ValueError(f"Invalid or duplicate PMCID: {pmcid}")
        if (
            record.get("discarded")
            or record.get("upstream_excluded")
            or record.get("pipeline_status", "complete") != "complete"
        ):
            raise ValueError(
                f"Case is an exclusion or still needs upstream work: {pmcid}"
            )
        ehr = record.get("generated_ehr_after_correction", record.get("ehr"))
        report = record.get("case_report")
        if not isinstance(ehr, str) or not ehr.strip():
            raise ValueError(f"Missing corrected discharge note for {pmcid}.")
        ehr_hash = text_sha(ehr)
        expected_ehr_hash = record.get("corrected_ehr_sha256")
        if expected_ehr_hash is None and "generated_ehr_after_correction" not in record:
            expected_ehr_hash = record.get("ehr_sha256")
        if expected_ehr_hash and expected_ehr_hash != ehr_hash:
            raise ValueError(f"Corrected note hash mismatch for {pmcid}.")
        report_hash = text_sha(report) if isinstance(report, str) else None
        if record.get("source_sha256") and record["source_sha256"] != report_hash:
            raise ValueError(f"Case report hash mismatch for {pmcid}.")
        note = {
            "pmcid": pmcid,
            "article_title": record.get("article_title", record.get("title")),
            "ehr": ehr,
            "ehr_sha256": ehr_hash,
            "case_report": report,
            "source_sha256": report_hash,
        }
        notes.append(note)
        if "text" in tasks or "icd" in tasks:
            for position, text in enumerate(diagnoses(ehr), start=1):
                items.append(
                    {
                        "id": f"{pmcid}_d{position}",
                        "pmcid": pmcid,
                        "diagnosis_number": position,
                        "diagnosis": text,
                        "ehr_sha256": ehr_hash,
                    }
                )
        seen.add(pmcid)
    if sha(source) != source_hash:
        raise ValueError("The corrected notes changed during freezing.")

    for folder in ("data", "prompts", "batches", "icd_states", "logs"):
        (root / folder).mkdir(exist_ok=True)
    files = [root / "data/notes.jsonl", root / "data/diagnoses.jsonl"]
    write_rows(files[0], notes)
    write_rows(files[1], items)
    needed = [task for task in tasks if task in SCALAR_TASKS]
    if "icd" in tasks:
        needed.extend(("icd_1", "icd_2"))
    for task in needed:
        source_name = (
            "surgery_parent" if task == "surgery" and preset == "parent" else task
        )
        prompt = root / "prompts" / f"{task}.txt"
        shutil.copyfile(PROJECT / "prompts" / f"{source_name}.txt", prompt)
        files.append(prompt)
    cfg = load(PROJECT / "configs" / "labels.json")
    cfg.update(
        tasks=tasks,
        preset=preset,
        source_jsonl_sha256=source_hash,
        note_count=len(notes),
        diagnosis_count=len(items),
        icd_database=str(database) if "icd" in tasks else None,
        icd_database_sha256=sha(database) if "icd" in tasks else None,
    )
    cfg_path = root / "config.pending.json"
    save(cfg_path, cfg)
    digests = {path.relative_to(root).as_posix(): sha(path) for path in files}
    digests["config.json"] = sha(cfg_path)
    save(root / "frozen_manifest.json", {"sha256": digests})
    cfg_path.replace(root / "config.json")


def verify_database(config):
    if "icd" in config["tasks"]:
        path = Path(config["icd_database"])
        if not path.is_file() or sha(path) != config["icd_database_sha256"]:
            raise ValueError("The frozen ICD index file is missing or has changed.")


def verify(root):
    frozen = load(root / "frozen_manifest.json", {})
    if not frozen:
        raise ValueError("Initialize the run with prepare and --source.")
    config = root / "config.json"
    pending = root / "config.pending.json"
    hashes = frozen["sha256"]
    if (
        not config.exists()
        and pending.is_file()
        and sha(pending) == hashes["config.json"]
    ):
        pending.replace(config)
    for relative, expected in hashes.items():
        path = root / relative
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Frozen labeling input changed: {relative}")
    cfg = load(config)
    verify_database(cfg)
    return (
        cfg,
        list(rows(root / "data/notes.jsonl")),
        list(rows(root / "data/diagnoses.jsonl")),
    )
