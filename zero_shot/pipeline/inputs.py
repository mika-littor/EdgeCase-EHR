"""Freeze admission forecasts and discharge-note hypothesis requests."""

import csv
import json
import re
from pathlib import Path

from . import hypotheses
from .common import load, rows, save, sha, text_sha, write_rows
from .requests import build, prompt_name
from .sections import sections

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / "configs/settings.json"
ADMISSION = (
    "Allergies",
    "Chief Complaint",
    "History of Present Illness",
    "Past Medical History",
    "Social History",
    "Family History",
    "Physical Exam",
    "Medications on Admission",
)


def source_file(path):
    if not path.is_dir():
        return path
    path_manifest = path / "dataset_manifest.json"
    manifest = load(path_manifest, {})
    if not manifest.get("complete") or not manifest.get("sha256", {}).get(
        "task_labels.jsonl"
    ):
        raise ValueError(
            "Supply a completed task labeling dataset or a standalone JSONL/CSV file."
        )
    for name in ("completion_audit.json", "task_labels.jsonl"):
        file = path / name
        if not file.is_file() or sha(file) != manifest["sha256"].get(name):
            raise ValueError(f"Task labeling dataset hash mismatch for {name}.")
    if not load(path / "completion_audit.json")["checks_passed"]:
        raise ValueError("Task labeling completion audit did not pass.")
    return path / "task_labels.jsonl"


def records(path):
    if path.suffix.lower() == ".csv":
        csv.field_size_limit(10_000_000)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            yield from csv.DictReader(handle)
    else:
        yield from rows(path)


def surgery(value):
    if type(value) is int and value in {0, 1}:
        return value
    if isinstance(value, str) and value in {"0", "1"}:
        return int(value)
    raise ValueError("A reference surgery label must be 0 or 1.")


def admission_record(row):
    pmcid = row["pmcid"]
    note = row.get("admission_note")
    if note is not None:
        if not isinstance(note, str) or not note.strip():
            raise ValueError(f"Missing admission note for {pmcid}.")
        admission, duplicate = sections(note)
        if tuple(admission) != ADMISSION or duplicate:
            raise ValueError(
                f"Preprojected note lacks the exact eight-section layout: {pmcid}"
            )
        digest = text_sha(note)
        if row.get("admission_sha256") and row["admission_sha256"] != digest:
            raise ValueError(f"Admission note hash mismatch: {pmcid}")
        return (
            dict(
                pmcid=pmcid,
                admission_note=note,
                admission_sha256=digest,
                source_ehr_sha256=row.get("source_ehr_sha256"),
            ),
            None,
        )
    ehr = row.get("ehr", row.get("generated_ehr_after_correction"))
    if not isinstance(ehr, str) or not ehr.strip():
        raise ValueError(f"Missing corrected EHR for {pmcid}.")
    digest = text_sha(ehr)
    if row.get("ehr_sha256") and "ehr" in row and row["ehr_sha256"] != digest:
        raise ValueError(f"Corrected EHR hash mismatch: {pmcid}")
    parsed, duplicate = sections(ehr)
    note = "\n\n".join(header + ":\n" + parsed.get(header, "") for header in ADMISSION)
    missing = [header for header in ADMISSION if header not in parsed]
    check, repeated = sections(note)
    if tuple(check) != ADMISSION or repeated:
        raise ValueError(
            f"Could not verify projected admission section boundaries: {pmcid}"
        )
    flags = dict(
        pmcid=pmcid,
        missing_retained_headers=missing,
        duplicate_source_headers=duplicate,
    )
    return dict(
        pmcid=pmcid,
        admission_note=note,
        admission_sha256=text_sha(note),
        source_ehr_sha256=digest,
    ), (flags if missing or duplicate else None)


def prepare(root, source, routing, requested_settings, tasks):
    source = source_file(source)
    if not source.is_file() or (routing and not routing.is_file()):
        raise ValueError("Source and optional routing files must exist.")
    cfg = load(CONFIG)
    profiles = cfg["settings"]
    settings = (
        list(profiles)
        if requested_settings == ["all"]
        else list(dict.fromkeys(requested_settings))
    )
    if not settings or any(name not in profiles for name in settings):
        raise ValueError(
            "Select recorded settings with --settings. Use list-settings to see the values."
        )
    # Re-preparing a previously frozen run keeps its original default task selection.
    if tasks is None and (root / "execution/manifest.json").exists():
        previous = verify(root)["identity"]["tasks"]
        if previous == [task for task in cfg["caps"] if task != "aof"]:
            tasks = previous
    tasks = list(cfg["caps"]) if tasks is None else list(dict.fromkeys(tasks))
    if not tasks or not set(tasks) <= {*cfg["caps"], hypotheses.TASK}:
        raise ValueError("Select one or more recorded forecast tasks.")
    include_discharge = hypotheses.TASK in tasks
    include_admission = any(task != hypotheses.TASK for task in tasks)
    identity = dict(
        source_sha256=sha(source),
        routing_sha256=sha(routing) if routing else None,
        settings=settings,
        tasks=tasks,
    )
    manifest = root / "execution/manifest.json"
    if manifest.exists():
        old = verify(root)
        if old["identity"] != identity:
            raise ValueError(
                "This run directory already contains a different frozen request set."
            )
        return old
    by_case = {}
    if routing:
        for record in records(routing):
            pmcid = record["pmcid"]
            if pmcid in by_case:
                raise ValueError(f"Duplicate routing PMCID: {pmcid}")
            by_case[pmcid] = record

    notes, discharge, positive, flags, pmcids, seen = [], [], set(), [], [], set()
    for row in records(source):
        pmcid = row["pmcid"]
        if not re.fullmatch(r"PMC[0-9]+", pmcid) or pmcid in seen:
            raise ValueError(f"Invalid or duplicate source PMCID: {pmcid}")
        seen.add(pmcid)
        pmcids.append(pmcid)
        if include_discharge:
            discharge.append(hypotheses.discharge_record(row))
        if include_admission:
            note, flag = admission_record(row)
            notes.append(note)
            if flag:
                flags.append(flag)
        if "pod_positive" in tasks:
            reference = by_case.get(pmcid) if routing else row
            if reference is None or "operating_room_surgery" not in reference:
                raise ValueError(
                    f"The surgery-positive POD arm needs a pre-existing surgery label for {pmcid}."
                )
            label = surgery(reference["operating_room_surgery"])
            if routing:
                if (
                    row.get("operating_room_surgery") is not None
                    and surgery(row["operating_room_surgery"]) != label
                ):
                    raise ValueError(f"Surgery routing labels disagree: {pmcid}")
                evidence_hash = reference.get(
                    "ehr_sha256", reference.get("source_ehr_sha256")
                )
                if (
                    evidence_hash
                    and note["source_ehr_sha256"]
                    and evidence_hash != note["source_ehr_sha256"]
                ):
                    raise ValueError(
                        f"Surgery routing was generated for a different corrected EHR: {pmcid}"
                    )
            if label:
                positive.add(pmcid)
    if not pmcids:
        raise ValueError("The forecasting cohort is empty.")
    if sha(source) != identity["source_sha256"] or (
        routing and sha(routing) != identity["routing_sha256"]
    ):
        raise ValueError("Input or routing file changed during preparation.")

    note_hashes = {}
    if include_admission:
        note_file = root / "inference/admission_notes.jsonl"
        write_rows(note_file, notes)
        save(root / "inference/projection_flags.json", flags)
        note_hashes["admission_notes_sha256"] = sha(note_file)
    if include_discharge:
        discharge_file = root / "inference/discharge_notes.jsonl"
        write_rows(discharge_file, discharge)
        note_hashes["discharge_notes_sha256"] = sha(discharge_file)
    prompts, frozen = {}, {}
    for name in dict.fromkeys(prompt_name(task) for task in tasks):
        original = PROJECT / "prompts" / f"{name}.txt"
        destination = root / "prompts" / original.name
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes(original.read_bytes())
        if name == hypotheses.TASK:
            text = destination.read_bytes().decode("utf-8")
            placeholder = "{discharge_note}"
        else:
            text = destination.read_text(encoding="utf-8")
            placeholder = "{admission_note}"
        if text.count(placeholder) != 1:
            raise ValueError(f"Expected one {placeholder} placeholder in {name}.")
        prompts[name] = text
        frozen[destination.relative_to(root).as_posix()] = sha(destination)

    parts = []
    for setting in settings:
        profile = profiles[setting]
        for task in tasks:
            prompt = prompts[prompt_name(task)]
            full_note = task == hypotheses.TASK
            cap = (
                hypotheses.token_cap(profile)
                if full_note
                else profile.get("caps", {}).get(task, cfg["caps"][task])
            )
            request_limit = cfg["batch_max_requests"]
            if full_note:
                request_limit = hypotheses.SHARD_REQUEST_LIMITS.get(
                    profile["provider"], request_limit
                )
            buffer, used = [], 0
            for note in discharge if full_note else notes:
                if task == "pod_positive" and note["pmcid"] not in positive:
                    continue
                request = (
                    hypotheses.build(profile, note, prompt, cap)
                    if full_note
                    else build(profile, task, note, prompt, cap)
                )
                size = len(json.dumps(request, ensure_ascii=False).encode()) + 1
                if size > cfg["batch_max_bytes"]:
                    raise ValueError("A request exceeds the shard byte limit.")
                if buffer and (
                    len(buffer) == request_limit or used + size > cfg["batch_max_bytes"]
                ):
                    append_shard(
                        root, parts, setting, profile, task, prompt, cap, buffer
                    )
                    buffer, used = [], 0
                buffer.append(request)
                used += size
            if buffer:
                append_shard(root, parts, setting, profile, task, prompt, cap, buffer)
    bundle = dict(
        identity=identity,
        pmcids=pmcids,
        parts=parts,
        positive=sorted(positive),
        frozen_prompt_hashes=frozen,
        request_count=sum(p["requests"] for p in parts),
        completion_window=cfg["completion_window"],
        anthropic_version=cfg["anthropic_version"],
        **note_hashes,
    )
    save(manifest, bundle)
    return bundle


def append_shard(root, parts, setting, profile, task, prompt, cap, requests):
    path = (
        root
        / "batches"
        / profile["provider"]
        / f"part_{len(parts) + 1:06d}"
        / "requests.jsonl"
    )
    write_rows(path, requests)
    parts.append(
        dict(
            profile,
            setting=setting,
            task=task,
            prompt_sha256=text_sha(prompt),
            cap=cap,
            file=path.relative_to(root).as_posix(),
            requests=len(requests),
            sha256=sha(path),
        )
    )


def verify(root):
    bundle = load(root / "execution/manifest.json")
    if bundle is None:
        raise ValueError("Prepare the run before submitting or collecting forecasts.")
    expected = dict(bundle["frozen_prompt_hashes"])
    tasks = bundle["identity"]["tasks"]
    if any(task != hypotheses.TASK for task in tasks):
        expected["inference/admission_notes.jsonl"] = bundle["admission_notes_sha256"]
    if hypotheses.TASK in tasks:
        expected["inference/discharge_notes.jsonl"] = bundle["discharge_notes_sha256"]
    expected.update({part["file"]: part["sha256"] for part in bundle["parts"]})
    for name, digest in expected.items():
        path = root / name
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Frozen forecast input changed: {name}")
    return bundle
