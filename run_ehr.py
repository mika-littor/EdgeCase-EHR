"""Build or verify an EHR cohort with the paper's three Python pipelines."""

import argparse
from datetime import date
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

from ehr_creation.project_schema import projected_records
from ehr_creation.pipeline.common import rows, write_rows, save, sha


ROOT = Path(__file__).resolve().parent
FILTRATION = "01_filtration"
CONSTRUCTION = "02_ehr_creation"
CORRECTION = "03_error_pipeline"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_manifest(stage, primary):
    """Check completion, the audit, and every file covered by the stage manifest."""
    dataset = stage / "dataset"
    manifest = read_json(dataset / "dataset_manifest.json")
    hashes = manifest["sha256"]
    if not manifest.get("complete") or not {primary, "completion_audit.json"} <= hashes.keys():
        raise ValueError(f"Incomplete dataset in {stage.name}")
    for name, expected in hashes.items():
        path = dataset / name
        if path.resolve().parent != dataset.resolve():
            raise ValueError(f"Invalid dataset file in {stage.name}: {name}")
        with path.open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"Dataset checksum mismatch in {stage.name}: {name}")
    if not read_json(dataset / "completion_audit.json").get("checks_passed"):
        raise ValueError(f"Completion audit failed in {stage.name}")
    return manifest


def verify(directory):
    reports = dataset_manifest(directory / FILTRATION, "case_reports.jsonl")
    notes = dataset_manifest(directory / CONSTRUCTION, "constructed_ehrs.jsonl")
    curated = dataset_manifest(directory / CORRECTION, "curated_ehrs.jsonl")
    error_config = read_json(directory / CORRECTION / "config.json")
    if (reports["sha256"]["case_reports.jsonl"] != notes["input_sha256"]
            or reports["records"] != notes["input_count"]):
        raise ValueError("Construction used a different filtered cohort.")
    if (notes["sha256"]["constructed_ehrs.jsonl"] != error_config["source_jsonl_sha256"]
            or error_config["input_sha256"] != curated["source_input_sha256"]
            or notes["records"] != curated["all_records"]):
        raise ValueError("The error pipeline used a different constructed cohort.")
    release = directory / "04_standardized"
    if release.exists():
        manifest = read_json(release / "manifest.json")
        if (manifest["source_sha256"] != curated["sha256"]["curated_ehrs.jsonl"]
                or manifest["records"] != curated["curated_records"]
                or manifest["sha256"] != sha(release / "curated_ehrs.jsonl")):
            raise ValueError("Standardized export checksum or source mismatch.")
    return {
        "publication_start": reports["publication_start"],
        "publication_end": reports["publication_end"],
        "filtered_reports": reports["records"],
        "constructed_ehrs": notes["records"],
        "curated_ehrs": curated["curated_records"],
    }


def stage(name, action, directory, *options):
    command = [sys.executable, str(ROOT / name / "run.py"), action,
               "--run-dir", str(directory), *map(str, options)]
    print(f"{name} {action}", flush=True)
    subprocess.run(command, check=True)


def build(directory, cohort, start, end):
    filtration = directory / FILTRATION
    creation = directory / CONSTRUCTION
    correction = directory / CORRECTION
    options = ["--cohort", cohort]
    if start is not None:
        options.extend(["--start-date", start, "--end-date", end])
    stage("download_and_filtration", "download", filtration, *options)
    stage("download_and_filtration", "prepare", filtration)
    if not (filtration / "dataset/dataset_manifest.json").is_file():
        stage("download_and_filtration", "filter", filtration)
    dataset_manifest(filtration, "case_reports.jsonl")

    stage("ehr_creation", "prepare", creation, "--cohort", cohort,
          "--source", filtration / "dataset")
    stage("ehr_creation", "watch", creation)
    dataset_manifest(creation, "constructed_ehrs.jsonl")

    stage("error_pipeline", "prepare", correction, "--preset", cohort,
          "--source", creation / "dataset")
    stage("error_pipeline", "watch", correction)
    audited = dataset_manifest(correction, "curated_ehrs.jsonl")
    release = directory / "04_standardized"
    target = release / "curated_ehrs.jsonl"
    source = correction / "dataset/curated_ehrs.jsonl"
    write_rows(target, projected_records(rows(source), "generated_ehr_after_correction"))
    save(release / "manifest.json", {
        "source_sha256": audited["sha256"][source.name], "records": audited["curated_records"],
        "sha256": sha(target),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("run", help="Download reports and submit or resume model batches")
    live.add_argument("--cohort", required=True, choices=("parent", "extension"))
    live.add_argument("--start-date", type=date.fromisoformat)
    live.add_argument("--end-date", type=date.fromisoformat)
    check = commands.add_parser("verify", help="Check saved datasets and handoffs offline")
    for command in (live, check):
        command.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    try:
        if args.command == "run":
            if (args.start_date is None) != (args.end_date is None):
                parser.error("Provide both publication dates or omit both to use the preset.")
            if args.start_date and args.start_date > args.end_date:
                parser.error("--start-date must be on or before --end-date.")
            build(directory, args.cohort, args.start_date, args.end_date)
        print(json.dumps(verify(directory), indent=2))
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"EHR workflow: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
