"""Freeze forecast/reference inputs and register disjoint judge requests."""

import csv
import gzip
import json
import re
import sqlite3
from pathlib import Path

from zero_shot.pipeline.common import load, save, sha, text_sha

from .protocols import Judges, PROMPTS, ENDPOINT, RECALL, encode, identifier

PROJECT = Path(__file__).resolve().parents[1]
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reference (pmcid TEXT PRIMARY KEY, items TEXT NOT NULL, ehr TEXT);
CREATE TABLE IF NOT EXISTS forecasts (
    id TEXT PRIMARY KEY, pmcid TEXT REFERENCES reference(pmcid), model TEXT NOT NULL,
    effort TEXT NOT NULL, predicted TEXT, job TEXT, failure TEXT,
    UNIQUE(pmcid, model, effort)
);
CREATE TABLE IF NOT EXISTS recall_items (
    forecast TEXT NOT NULL REFERENCES forecasts(id), position INTEGER NOT NULL,
    job TEXT NOT NULL, PRIMARY KEY(forecast, position)
);
CREATE TABLE IF NOT EXISTS parts (
    number INTEGER PRIMARY KEY, stage INTEGER NOT NULL, file TEXT NOT NULL UNIQUE,
    digest TEXT NOT NULL, count INTEGER NOT NULL, collected INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS jobs (
    stage INTEGER NOT NULL, id TEXT NOT NULL, payload TEXT NOT NULL, result TEXT,
    attempts INTEGER NOT NULL DEFAULT 0, part INTEGER REFERENCES parts(number),
    failure TEXT, retryable INTEGER NOT NULL DEFAULT 1, PRIMARY KEY(stage,id)
);
CREATE INDEX IF NOT EXISTS pending_jobs ON jobs(stage, part, attempts, id);
"""


def connect(root):
    db = sqlite3.connect(root / "judge.sqlite3")
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA)
    return db


def meta(db, key, default=None):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row["value"]) if row else default


def set_meta(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, encode(value, True)))


def data_rows(path):
    if path.suffix.lower() == ".csv":
        csv.field_size_limit(10_000_000)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            yield from csv.DictReader(handle)
    elif path.suffix.lower() == ".json":
        value = load(path)
        if isinstance(value, dict):
            value = value["cases"]
        yield from value
    else:
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def input_file(path, forecast=False, conclusions=False):
    if path.is_file():
        return path
    if not path.is_dir():
        raise ValueError(f"Input path does not exist: {path}")
    if forecast or conclusions:
        path = path / "results" if (path / "results").is_dir() else path
        manifest = load(path / "manifest.json", {})
        target = path / ("forecasts.jsonl" if forecast else "findings.jsonl")
        digest = manifest.get("forecast_sha256" if forecast else "findings_sha256")
    else:
        manifest = load(path / "dataset_manifest.json", {})
        target = path / "task_labels.jsonl"
        digest = manifest.get("sha256", {}).get(target.name)
    if not manifest.get("complete") or not target.is_file() or sha(target) != digest:
        raise ValueError(f"Expected an audited, complete input directory: {path}")
    return target


def item_list(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError("Expected a list of nonempty clinical strings.")
    return value


def add_job(db, stage, key, payload):
    as_text = encode(payload, True)
    inserted = db.execute(
        "INSERT OR IGNORE INTO jobs(stage,id,payload) VALUES(?,?,?)",
        (stage, key, as_text),
    ).rowcount
    if not inserted:
        old = db.execute(
            "SELECT payload FROM jobs WHERE stage=? AND id=?", (stage, key)
        ).fetchone()
        if old["payload"] != as_text:
            raise ValueError(f"Different inputs share judge identity {key}.")


def reference_record(row, protocol):
    pmcid = row.get("pmcid", row.get("case", row.get("case_id")))
    if not isinstance(pmcid, str) or not re.fullmatch(r"PMC[0-9]+", pmcid):
        raise ValueError(f"Invalid reference PMCID: {pmcid}")
    if protocol in ("conclusions", RECALL):
        items = row.get("case_conclusions", row.get("statements"))
        if items is None and "findings" in row:
            items = [entry["statement"] for entry in row["findings"]]
        return pmcid, encode(item_list(items), True), None
    reference = row.get("textual_discharge_diagnoses", row.get("reference_diagnoses"))
    ehr = row.get("ehr", row.get("generated_ehr_after_correction"))
    if protocol == "diagnosis" and (not isinstance(ehr, str) or not ehr.strip()):
        raise ValueError(f"Corrected discharge note missing for {pmcid}.")
    if (
        isinstance(ehr, str)
        and row.get("ehr_sha256")
        and "ehr" in row
        and row["ehr_sha256"] != text_sha(ehr)
    ):
        raise ValueError(f"Reference discharge note hash changed: {pmcid}.")
    return (
        pmcid,
        encode(item_list(reference), True),
        ehr if protocol == "diagnosis" else None,
    )


def forecast_identity(row):
    pmcid = row.get("pmcid", row.get("case"))
    key = row.get("custom_id", row.get("id"))
    model, effort = row.get("model"), row.get("effort", row.get("reasoning_setting"))
    if key and "__" in key:
        components = key.split("__")
        model, effort = model or components[0], effort or components[1]
    if not isinstance(pmcid, str) or not re.fullmatch(r"PMC[0-9]+", pmcid):
        raise ValueError("Expected a valid forecast PMCID.")
    if not all(isinstance(item, str) and item for item in (model, effort)):
        raise ValueError(f"Forecast lacks its model and reasoning identity: {pmcid}.")
    if not key:
        key = f"{model}__{effort}__{pmcid}"
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
            key = identifier("forecast_", [model, effort, pmcid])
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
        raise ValueError("Invalid forecast request ID.")
    return key, pmcid, model, effort


def freeze(db, root, forecasts, references, protocol, shortlist_model, settings):
    forecasts = input_file(forecasts, forecast=True)
    references = input_file(references, conclusions=protocol in ("conclusions", RECALL))
    config = {
        "protocol": protocol,
        "shortlist_model": shortlist_model,
        "settings": sorted(set(settings or [])),
        "forecast_sha256": sha(forecasts),
        "reference_sha256": sha(references),
        "prompt_hashes": {
            name: sha(PROJECT / "prompts" / name) for name in PROMPTS[protocol]
        },
        "completion_window": "24h",
    }
    old = meta(db, "config")
    if old is not None:
        if old != config:
            raise ValueError(
                "This directory is already frozen for a different judge or inputs."
            )
        return verify(db, root)
    frozen = root / "prompts"
    frozen.mkdir(exist_ok=True)
    for name, expected in config["prompt_hashes"].items():
        destination = frozen / name
        destination.write_bytes((PROJECT / "prompts" / name).read_bytes())
        if sha(destination) != expected:
            raise ValueError(f"Prompt changed while freezing: {name}")
    judges = Judges(root, config)
    expected_task = (
        "conclusions" if protocol in ("conclusions", RECALL) else "diagnosis_text"
    )
    with db:
        db.executemany(
            "INSERT INTO reference VALUES (?,?,?)",
            (reference_record(row, protocol) for row in data_rows(references)),
        )
        for row in data_rows(forecasts):
            if row.get("task", expected_task) != expected_task:
                continue
            key, pmcid, model, effort = forecast_identity(row)
            if config["settings"] and f"{model}:{effort}" not in config["settings"]:
                continue
            ref = db.execute(
                "SELECT items FROM reference WHERE pmcid=?", (pmcid,)
            ).fetchone()
            if ref is None:
                raise ValueError(f"The frozen references lack {pmcid}.")
            if type(row.get("valid_output")) is not bool:
                raise ValueError(f"Forecast has no explicit validity state: {key}")
            valid = row["valid_output"]
            predicted = (
                item_list(row.get("statements", row.get("parsed_prediction")))
                if valid
                else None
            )
            gold = json.loads(ref["items"])
            job = None
            if valid and predicted and gold and protocol != RECALL:
                job = judges.input_key(key, predicted, gold)
                add_job(db, 1, job, [predicted, gold])
            failure = (
                None
                if valid
                else row.get("failure")
                or row.get("finish_reason")
                or "invalid_zero_shot"
            )
            db.execute(
                "INSERT INTO forecasts VALUES (?,?,?,?,?,?,?)",
                (
                    key,
                    pmcid,
                    model,
                    effort,
                    encode(predicted, True) if valid else None,
                    job,
                    failure,
                ),
            )
            if protocol == RECALL and predicted:
                for position, reference in enumerate(gold):
                    job = identifier("ref_", [pmcid, reference, predicted], True)
                    add_job(db, 1, job, [reference, predicted])
                    db.execute(
                        "INSERT INTO recall_items VALUES (?,?,?)", (key, position, job)
                    )
        if not db.execute("SELECT 1 FROM forecasts LIMIT 1").fetchone():
            raise ValueError("No forecasts matched the selected task and settings.")
        if (
            sha(forecasts) != config["forecast_sha256"]
            or sha(references) != config["reference_sha256"]
        ):
            raise ValueError("A judge input changed while freezing.")
        set_meta(db, "config", config)
    save(root / "inputs.json", config)
    return config


def verify(db, root):
    config = meta(db, "config")
    if config is None:
        raise ValueError(
            "Prepare the run before submitting or collecting judge requests."
        )
    for name, digest in config["prompt_hashes"].items():
        if sha(root / "prompts" / name) != digest:
            raise ValueError(f"Frozen judge prompt changed: {name}")
    return config


def limits(judges, stage):
    if judges.name == RECALL:
        return 3000, 3
    if judges.name == "conclusions":
        return (3000 if stage == 1 else 4000), 4 if stage == 1 else 3
    if judges.name == "diagnosis":
        return (2000 if stage == 1 else 4000), 3
    return 250, 3


def create_parts(db, root, judges, stage):
    limit, attempts = limits(judges, stage)
    compact = judges.name in {"conclusions", "diagnosis-text-only"}
    query = """
        SELECT id,payload,attempts FROM jobs
        WHERE stage=? AND result IS NULL AND part IS NULL AND attempts<? AND retryable=1
        ORDER BY attempts, id LIMIT ?
    """
    while jobs := list(db.execute(query, (stage, attempts, limit))):
        number = db.execute("SELECT COALESCE(MAX(number)+1,0) FROM parts").fetchone()[0]
        path = root / f"stage{stage}" / f"part_{number:05d}" / "requests.jsonl"
        buffer, scheduled, size = [], [], 0
        for job in jobs:
            entry = json.loads(job["payload"])
            note = None
            if stage == 2 and judges.name == "diagnosis":
                note = db.execute(
                    "SELECT ehr FROM reference WHERE pmcid=?", (entry[0],)
                ).fetchone()[0]
            body = judges.body(stage, entry, job["attempts"] + 1, note)
            row = (
                encode(
                    dict(custom_id=job["id"], method="POST", url=ENDPOINT, body=body),
                    compact,
                )
                + "\n"
            )
            length = len(row.encode("utf-8"))
            if length > 80_000_000:
                raise ValueError(
                    f"Judge request exceeds the shard byte limit: {job['id']}"
                )
            if buffer and size + length > 80_000_000:
                break
            buffer.append(row)
            scheduled.append(job)
            size += length
            if job["attempts"] and len(buffer) >= 500:
                break
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.writelines(buffer)
        temporary.replace(path)
        with db:
            db.execute(
                "INSERT INTO parts VALUES(?,?,?,?,?,0)",
                (
                    number,
                    stage,
                    path.relative_to(root).as_posix(),
                    sha(path),
                    len(buffer),
                ),
            )
            db.executemany(
                "UPDATE jobs SET part=?,attempts=attempts+1 WHERE stage=? AND id=?",
                ((number, stage, job["id"]) for job in scheduled),
            )


def prepare_pairs(db, judges):
    if not judges.two_stage or meta(db, "pairs_prepared", False):
        return
    _, attempts = limits(judges, 1)
    if db.execute(
        """SELECT 1 FROM jobs WHERE stage=1 AND result IS NULL
        AND (part IS NOT NULL OR (retryable=1 AND attempts<?)) LIMIT 1""",
        (attempts,),
    ).fetchone():
        return
    with db:
        forecasts = db.execute("""
            SELECT f.pmcid, f.predicted, r.items, j.result FROM forecasts f
            JOIN reference r USING(pmcid) JOIN jobs j ON j.stage=1 AND j.id=f.job
            WHERE j.result IS NOT NULL
            ORDER BY f.pmcid, f.id
        """)
        for pmcid, predicted, reference, result in forecasts:
            a, b, pairs = map(json.loads, (predicted, reference, result))
            for i, j in pairs:
                add_job(db, 2, judges.pair_key(pmcid, a[i], b[j]), [pmcid, a[i], b[j]])
        set_meta(db, "pairs_prepared", True)
