"""Freeze the constructed EHRs, source reports, prompts, and execution settings."""

import re
import shutil
from pathlib import Path

from .common import load, rows, save, sha, text_sha, write_rows

PROJECT = Path(__file__).resolve().parents[1]
PRESETS = ("parent", "extension")
STAGES = ("detection", "correction", "verification")


def source_file(source):
    if not source.is_dir():
        return source
    path = source / "constructed_ehrs.jsonl"
    audit_path = source / "completion_audit.json"
    manifest = load(source / "dataset_manifest.json", {})
    audit = load(audit_path, {})
    if not manifest.get("complete") or not audit.get("checks_passed"):
        raise ValueError("The construction dataset directory needs a completed audit.")
    for file in (path, audit_path):
        if not file.is_file() or sha(file) != manifest["sha256"].get(file.name):
            raise ValueError(f"Construction package hash mismatch for {file.name}.")
    return path


def freeze(root, source, preset, format_recovery):
    source = source_file(source)
    if not source.is_file():
        raise ValueError(f"Constructed EHR JSONL does not exist: {source}")
    source_hash = sha(source)
    if (root / "frozen_manifest.json").exists():
        config, _ = verify(root)
        if (
            preset != config["preset"]
            or source_hash != config["source_jsonl_sha256"]
            or (
                format_recovery is not None
                and format_recovery != config["format_recovery"]
            )
        ):
            raise ValueError(
                "This run directory is already frozen for a different input or configuration."
            )
        return
    if (root / "config.json").exists():
        raise ValueError("Choose a fresh run directory with no existing config.json.")

    config = load(PROJECT / "configs" / f"{preset}.json")
    cohort_name = config.pop("cohort_name")
    cohort = config.pop("cohort")
    cases = []
    seen = set()
    for record in rows(source):
        pmcid = record.get("pmcid")
        if (
            not isinstance(pmcid, str)
            or not re.fullmatch(r"PMC[0-9]+", pmcid)
            or pmcid in seen
        ):
            raise ValueError(f"Invalid or duplicate PMCID: {pmcid}")
        report, ehr = record.get("case_report"), record.get("generated_ehr")
        if any(not isinstance(text, str) or not text.strip() for text in (report, ehr)):
            raise ValueError(f"Missing source report or generated EHR for {pmcid}.")
        report_hash = text_sha(report)
        if record.get("source_text_sha256", report_hash) != report_hash:
            raise ValueError(
                f"Source report differs from the construction input hash for {pmcid}."
            )
        cases.append(
            {
                "pmcid": pmcid,
                "case_report": report,
                "generated_ehr": ehr,
                "article_title": record.get("article_title", record.get("title")),
                "cohort": cohort_name,
                "source_sha256": report_hash,
                "ehr_sha256": text_sha(ehr),
            }
        )
        seen.add(pmcid)
    if sha(source) != source_hash:
        raise ValueError("The constructed EHR source changed during freezing.")

    for folder in ("data", "prompts", "batches", "paper", "logs"):
        (root / folder).mkdir(exist_ok=True)
    input_path = root / "data/input_cases.jsonl"
    assignments_path = root / "data/cohort_assignments.jsonl"
    write_rows(input_path, cases)
    identity_fields = ("pmcid", "cohort", "source_sha256", "ehr_sha256")
    write_rows(
        assignments_path,
        ({name: case[name] for name in identity_fields} for case in cases),
    )
    files = [input_path, assignments_path]
    for stage in STAGES:
        prompt = root / "prompts" / f"{stage}.txt"
        shutil.copyfile(PROJECT / "prompts" / preset / prompt.name, prompt)
        files.append(prompt)
    if format_recovery is not None:
        config["format_recovery"] = format_recovery
    config.update(
        preset=preset,
        input_count=len(cases),
        input_sha256=sha(input_path),
        source_jsonl_sha256=source_hash,
        cohorts={cohort_name: {**cohort, "count": len(cases)}},
    )
    pending = root / "config.pending.json"
    save(pending, config)
    digests = {path.relative_to(root).as_posix(): sha(path) for path in files}
    digests["config.json"] = sha(pending)
    save(root / "frozen_manifest.json", {"sha256": digests})
    pending.replace(root / "config.json")


def verify(root):
    manifest = load(root / "frozen_manifest.json")
    if not manifest or "config.json" not in manifest["sha256"]:
        raise ValueError("Initialize a new run with prepare, --source, and --preset.")
    config_path = root / "config.json"
    pending = root / "config.pending.json"
    if (
        not config_path.exists()
        and pending.is_file()
        and sha(pending) == manifest["sha256"]["config.json"]
    ):
        pending.replace(config_path)
    for relative, expected in manifest["sha256"].items():
        path = root / relative
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Frozen input changed: {relative}")
    config = load(config_path)
    cases = list(rows(root / "data/input_cases.jsonl"))
    if len(cases) != config["input_count"] or len(
        {case["pmcid"] for case in cases}
    ) != len(cases):
        raise ValueError("Frozen case identities do not reconcile.")
    return config, cases
