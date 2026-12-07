"""Read filtered reports and freeze the cohort, provenance, prompts, and settings."""

import re
import shutil
from pathlib import Path

from .common import load, rows, save, sha, write_rows

PROJECT = Path(__file__).resolve().parents[1]
COHORTS = ("parent", "extension")


def input_files(source, metadata):
    if not source.is_dir():
        return source, metadata
    if metadata is not None:
        raise ValueError("Pass --metadata with a case-report JSONL file.")
    manifest = load(source / "dataset_manifest.json", {})
    audit = load(source / "completion_audit.json", {})
    if not manifest.get("complete") or not audit.get("checks_passed"):
        raise ValueError(
            "The filtration dataset directory must have a completed audit."
        )
    names = (
        "case_reports.jsonl",
        "case_report_metadata.jsonl",
        "completion_audit.json",
    )
    for name in names:
        if not (source / name).is_file() or sha(source / name) != manifest[
            "sha256"
        ].get(name):
            raise ValueError(f"Filtration package hash mismatch for {name}.")
    return source / names[0], source / names[1]


def read_cases(path):
    if not path.is_file():
        raise ValueError(f"Case-report JSONL does not exist: {path}")
    cases = list(rows(path))
    identifiers = set()
    for case in cases:
        pmcid = case.get("pmcid", "")
        content = case.get("content")
        if not isinstance(pmcid, str) or not re.fullmatch(r"PMC[0-9]+", pmcid):
            raise ValueError("Every case report needs a valid pmcid.")
        if pmcid in identifiers:
            raise ValueError(f"Duplicate case-report PMCID: {pmcid}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Case report {pmcid} has empty or missing content.")
        identifiers.add(pmcid)
    return cases


def metadata_rows(cases, path):
    if path is None:
        return [{"pmcid": case["pmcid"]} for case in cases]
    if not path.is_file():
        raise ValueError(f"Provenance JSONL does not exist: {path}")
    by_id = {}
    for row in rows(path):
        pmcid = row["pmcid"]
        if pmcid in by_id:
            raise ValueError(f"Duplicate PMCID in provenance: {pmcid}")
        by_id[pmcid] = row
    try:
        return [by_id[case["pmcid"]] for case in cases]
    except KeyError as error:
        raise ValueError(f"Missing source provenance for {error.args[0]}") from None


def freeze(root, source, metadata, cohort):
    source, metadata = input_files(source, metadata)
    if not source.is_file():
        raise ValueError(f"Case-report JSONL does not exist: {source}")
    digest = sha(source)
    cases = read_cases(source)
    provenance = metadata_rows(cases, metadata)
    existing = load(root / "frozen_manifest.json")
    if existing:
        cfg, _ = verify(root)
        if cfg["cohort"] != cohort or cfg["input_sha256"] != digest:
            raise ValueError(
                "This run directory is already frozen for a different input or cohort."
            )
        if provenance != list(rows(root / "data/input_metadata.jsonl")):
            raise ValueError(
                "This run directory is already frozen with different provenance."
            )
        return
    if (root / "config.json").exists():
        raise ValueError("Choose a fresh run directory with no existing config.json.")

    for folder in ("data", "prompts", "batches", "paper", "logs"):
        (root / folder).mkdir(exist_ok=True)
    target = root / "data/input_cases.jsonl"
    shutil.copyfile(source, target)
    if sha(target) != digest:
        raise ValueError("Source case reports changed during freezing.")
    target_metadata = root / "data/input_metadata.jsonl"
    write_rows(target_metadata, provenance)
    prompt_hashes = {}
    for stage, name in enumerate(("stage_01.txt", f"stage_02_{cohort}.txt"), start=1):
        destination = root / "prompts" / f"stage_{stage:02d}.txt"
        shutil.copyfile(PROJECT / "prompts" / name, destination)
        prompt_hashes[str(stage)] = sha(destination)
    cfg = load(PROJECT / "configs" / f"{cohort}.json")
    cfg.update(cohort=cohort, input_count=len(cases), input_sha256=digest)
    # The manifest is the completion marker. A crash before it can resume from
    # the temporary config on the next invocation.
    temporary_config = root / "config.pending.json"
    save(temporary_config, cfg)
    save(
        root / "frozen_manifest.json",
        {
            "input_count": len(cases),
            "input_sha256": digest,
            "metadata_sha256": sha(target_metadata),
            "metadata_supplied": metadata is not None,
            "prompt_text_sha256": prompt_hashes,
            "config_sha256": sha(temporary_config),
        },
    )
    temporary_config.replace(root / "config.json")


def verify(root):
    frozen = load(root / "frozen_manifest.json")
    if not frozen or "config_sha256" not in frozen:
        raise ValueError("Initialize a new run with the prepare command.")
    path = root / "config.json"
    pending = root / "config.pending.json"
    if (
        not path.exists()
        and pending.is_file()
        and sha(pending) == frozen["config_sha256"]
    ):
        pending.replace(path)
    if sha(path) != frozen["config_sha256"]:
        raise ValueError("The frozen run configuration changed.")
    cfg = load(path)
    files = {
        "data/input_cases.jsonl": frozen["input_sha256"],
        "data/input_metadata.jsonl": frozen["metadata_sha256"],
        "prompts/stage_01.txt": frozen["prompt_text_sha256"]["1"],
        "prompts/stage_02.txt": frozen["prompt_text_sha256"]["2"],
    }
    for relative, expected in files.items():
        if sha(root / relative) != expected:
            raise ValueError(f"The frozen run input changed: {relative}")
    cases = read_cases(root / "data/input_cases.jsonl")
    if len(cases) != cfg["input_count"] or len(cases) != frozen["input_count"]:
        raise ValueError("Frozen case-report count mismatch.")
    return cfg, cases
