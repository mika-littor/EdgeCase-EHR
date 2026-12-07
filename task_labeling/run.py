"""Generate task reference labels from complete corrected discharge notes."""

import argparse
from contextlib import contextmanager
import os
import time
from pathlib import Path

from pipeline import batch, dataset, icd, scalars
from pipeline.common import emit, now, save
from pipeline.inputs import PRESETS, PROJECT, TASKS, freeze, verify, verify_database
from pipeline.transport import redact


@contextmanager
def coordinator_lock(root):
    path = root / "coordinator.lock"
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            if not path.stat().st_size:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError(
                    "Another labeling coordinator owns the lock."
                ) from None
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "Another labeling coordinator owns the lock."
                ) from None
        try:
            save(
                root / "process.json",
                {"pid": os.getpid(), "started_at": now(), "state": "running"},
            )
            yield
        finally:
            save(
                root / "process.json",
                {"pid": os.getpid(), "stopped_at": now(), "state": "stopped"},
            )


def advance(root, config, notes, items, key, pod_key):
    for folder, manifest in batch.manifests(root):
        batch.collect(
            folder, manifest, pod_key if manifest["task"] == "pod" else key, config
        )
    scalars.prepare(root, config, notes)
    icd.advance(root, config, notes, items)
    deferred = set()
    for folder, manifest in batch.manifests(root):
        if manifest["model"] in deferred or (folder / "submission.json").exists():
            continue
        credential = pod_key if manifest["task"] == "pod" else key
        if not batch.submit(root, folder, manifest, credential, config):
            deferred.add(manifest["model"])
    status = dataset.publish(root, config, notes, items)
    emit(
        "progress",
        state=status["state"],
        records=status["records"],
        pending_batches=status["pending_batches"],
    )
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "once", "watch"))
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        help="Audited error dataset directory or corrected note JSONL",
    )
    parser.add_argument(
        "--tasks",
        choices=TASKS,
        nargs="+",
        help="Default is all tasks; POD also schedules surgery",
    )
    parser.add_argument("--preset", choices=PRESETS, help="Default is parent")
    parser.add_argument(
        "--icd-db", type=Path, help="Local simplified iMAGIC SQLite index"
    )
    parser.add_argument(
        "--interval", type=int, help="Seconds between watch passes, minimum 60"
    )
    args = parser.parse_args()
    if args.command != "prepare" and args.source:
        parser.error("--source applies to prepare")
    if not args.source and (args.tasks or args.preset or args.icd_db):
        parser.error("--tasks, --preset, and --icd-db require --source")
    root = args.run_dir.resolve()
    if (
        root == PROJECT
        or root in PROJECT.parents
        or (PROJECT in root.parents and PROJECT / "runs" not in root.parents)
    ):
        parser.error("--run-dir must be outside the project or a subdirectory of runs/")
    if not root.is_dir() and args.source is None:
        parser.error("Initialize the run with prepare and --source")
    root.mkdir(parents=True, exist_ok=True)
    with coordinator_lock(root):
        if args.source:
            freeze(
                root,
                args.source.resolve(),
                args.tasks,
                args.preset or "parent",
                args.icd_db.resolve() if args.icd_db else None,
            )
        config, notes, items = verify(root)
        if dataset.already_complete(root):
            emit("already_complete", run_dir=str(root))
            return 0
        if args.command == "prepare":
            scalars.prepare(root, config, notes)
            icd.advance(root, config, notes, items)
            dataset.publish(root, config, notes, items)
            return 0
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        pod_key = os.environ.get("OPENAI_POD_API_KEY", "").strip() or key
        if not key and notes and set(config["tasks"]) - {"text"}:
            parser.error("Set OPENAI_API_KEY to submit or collect model-backed labels")
        failures = 0
        while True:
            try:
                verify_database(config)
                status = advance(root, config, notes, items, key, pod_key)
                if status["complete"]:
                    return 0
                if status["state"] == "requires_attention":
                    emit("requires_attention", status_file=str(root / "status.json"))
                    return 1
                if args.command == "once":
                    return 0
                failures = 0
            except Exception as error:
                failures += 1
                detail = redact(redact(str(error), key), pod_key)
                save(
                    root / "logs/last_worker_error.json",
                    {"at": now(), "consecutive_errors": failures, "error": detail},
                )
                emit("coordinator_error", error=detail)
                if args.command == "once" or failures >= 5:
                    return 1
            time.sleep(max(60, args.interval or config["worker_interval_seconds"]))


if __name__ == "__main__":
    raise SystemExit(main())
