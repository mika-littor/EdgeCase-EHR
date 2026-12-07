"""Audit and correct constructed EHRs against their original case reports."""

import argparse
from contextlib import contextmanager
import os
import time
from pathlib import Path

from pipeline.batch import prepare_initial
from pipeline.common import emit, load, now, save
from pipeline.coordinator import advance, analyze
from pipeline.dataset import completed_dataset, progress
from pipeline.inputs import PRESETS, PROJECT, freeze, verify
from pipeline.transport import api, redact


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
                    "Another error pipeline coordinator owns the lock."
                ) from None
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "Another error pipeline coordinator owns the lock."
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "once", "watch"))
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        help="Construction dataset directory or constructed EHR JSONL",
    )
    parser.add_argument(
        "--preset",
        choices=PRESETS,
        help="Select the recorded prompt set when preparing a new run",
    )
    parser.add_argument(
        "--format-recovery",
        choices=("strict", "documented"),
        help="Override the preset's format recovery policy",
    )
    parser.add_argument(
        "--interval", type=int, help="Seconds between watch passes, minimum 60"
    )
    args = parser.parse_args()
    if args.command != "prepare" and (
        args.source or args.preset or args.format_recovery
    ):
        parser.error("--source, --preset, and --format-recovery apply to prepare")
    if bool(args.source) != bool(args.preset) or (
        args.format_recovery and not args.source
    ):
        parser.error(
            "Provide --source and --preset together. --format-recovery also requires --source."
        )
    root = args.run_dir.resolve()
    if (
        root == PROJECT
        or root in PROJECT.parents
        or (PROJECT in root.parents and PROJECT / "runs" not in root.parents)
    ):
        parser.error("--run-dir must be outside the project or a subdirectory of runs/")
    if not root.is_dir() and args.source is None:
        parser.error("Initialize a new run with prepare, --source, and --preset.")
    root.mkdir(parents=True, exist_ok=True)
    with coordinator_lock(root):
        if args.source:
            option = (
                args.format_recovery == "documented" if args.format_recovery else None
            )
            freeze(root, args.source.resolve(), args.preset, option)
        config, cases = verify(root)
        if completed_dataset(root):
            emit("already_complete", run_dir=str(root))
            return 0
        if args.command == "prepare":
            prepare_initial(root, config, cases)
            progress(root, config, analyze(root, config, cases))
            return 0
        if not cases:
            advance(root, config, cases, None)
            return 0

        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            parser.error("Set OPENAI_API_KEY to run once or watch.")
        model = next(iter(config["cohorts"].values()))["model"]
        access = api("models/" + model, key)
        save(
            root / "model_access_verification.json",
            {"checked_at": now(), "model_id": access["id"]},
        )
        failures = 0
        while True:
            try:
                status = advance(root, config, cases, key)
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
                detail = redact(str(error), key)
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
