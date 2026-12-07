"""Advance the two stages and recover retryable technical outcomes."""

import json

from .batch import collect, manifests, prepare_shards, submit
from .common import load, now, rows, save, text_sha
from .dataset import finalize, progress
from .inputs import verify
from .stage_01 import prepare_initial
from .stage_02 import prepare_rewrites


def outcome_maps(root):
    attempts = {1: {}, 2: {}}
    maps = {1: {}, 2: {}}
    for folder, meta in manifests(root):
        parsed = list(rows(folder / "parsed.jsonl"))
        for row in parsed:
            row = {**row, "part": folder.name}
            attempts[meta["stage"]].setdefault(row["pmcid"], []).append(row)
    for stage in [1, 2]:
        for pmcid, history in attempts[stage].items():
            resolved = [
                r for r in history if r["status"] in {"success", "model_rejection"}
            ]
            assert len(resolved) <= 1, (
                "A resolved request was submitted more than once: " + pmcid
            )
            maps[stage][pmcid] = resolved[0] if resolved else history[-1]
    return maps, attempts


def prepare_dependents(root, cfg, maps, attempts):
    items = manifests(root)
    registered = {stage: set() for stage in [1, 2]}
    pending = {stage: set() for stage in [1, 2]}
    for folder, m in items:
        registered[m["stage"]].update(m["pmcids"])
        if not (folder / "collected.json").exists():
            pending[m["stage"]].update(m["pmcids"])
    prepare_rewrites(root, cfg, maps[1], registered[2])
    source = {r["pmcid"]: r["content"] for r in rows(root / "data/input_cases.jsonl")}
    for stage in [1, 2]:
        retry = []
        parents = {}
        for pmcid, row in maps[stage].items():
            if (
                row["status"] != "technical_failure"
                or not row["retryable"]
                or pmcid in pending[stage]
            ):
                continue
            if (
                len(attempts[stage][pmcid])
                >= 1 + cfg["max_recovery_attempts_per_record"]
            ):
                continue
            text = source[pmcid] if stage == 1 else maps[1][pmcid]["model_output"]
            retry.append(
                {
                    "pmcid": pmcid,
                    "text": text,
                    "parent_draft_sha256": text_sha(text) if stage == 2 else None,
                }
            )
            parents[pmcid] = row["part"]
        if retry:
            prepare_shards(root, stage, retry, cfg, kind="recovery", retry_of=parents)


def advance(root, key):
    cfg, cases = verify(root)
    prepare_initial(root, cfg, cases)
    for folder, m in manifests(root):
        collect(folder, m, key, cfg)
    maps, attempts = outcome_maps(root)
    prepare_dependents(root, cfg, maps, attempts)
    parts = manifests(root)
    active = sum(
        bool((folder / "submission.json").exists())
        and not (folder / "collected.json").exists()
        for folder, m in parts
    )
    queue_limited = any(
        "token_limit_exceeded" in r.get("batch_error_codes", [])
        for s in [1, 2]
        for r in maps[s].values()
        if r["status"] == "technical_failure"
    )
    max_active = 1 if queue_limited else cfg["max_active_batches"]
    todo = [(f, m) for f, m in parts if not (f / "submission.json").exists()]
    todo.sort(
        key=lambda item: (
            0 if item[1]["stage"] == 2 else 1,
            0 if item[1]["kind"] == "recovery" else 1,
            item[0].name,
        )
    )
    for folder, m in todo:
        if active >= max_active:
            break
        submit(root, folder, m, key, cfg)
        active += 1
    status = progress(root, cfg, cases, maps, attempts)
    finalize(root, cfg, cases, maps, status)
    save(
        root / "runtime.json",
        {
            "updated_at": now(),
            "max_active_batches_effective": max_active,
            "queue_limit_observed": queue_limited,
        },
    )
    print(
        json.dumps(
            {
                "event": "progress",
                "complete": status["complete"],
                "submitted_unique": status["submitted_unique"],
                "constructed_ehrs": status["constructed_ehrs"],
                "pending_batches": status["pending_batches"],
            }
        ),
        flush=True,
    )
    return status["complete"]
