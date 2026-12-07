"""Build synthetic discharge summaries from the filtration stage's JSONL output."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

from pipeline.batch import api, redact
from pipeline.common import load, now, save
from pipeline.coordinator import advance, outcome_maps
from pipeline.dataset import completed_dataset, progress
from pipeline.inputs import COHORTS, PROJECT, freeze, verify
from pipeline.stage_01 import prepare_initial


@contextmanager
def coordinator_lock(root):
    path = root / "coordinator.lock"
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            if path.stat().st_size == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError(
                    "Another construction coordinator owns the lock."
                ) from None
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "Another construction coordinator owns the lock."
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
        "--source", type=Path, help="Filtration dataset directory or case-report JSONL"
    )
    parser.add_argument(
        "--metadata", type=Path, help="Optional provenance JSONL for a standalone input"
    )
    parser.add_argument(
        "--cohort",
        choices=COHORTS,
        help="Required with --source when preparing a new run",
    )
    parser.add_argument(
        "--interval", type=int, help="Seconds between watch iterations, minimum 60"
    )
    args = parser.parse_args()
    if args.command != "prepare" and (args.source or args.metadata or args.cohort):
        parser.error("--source, --metadata, and --cohort apply to prepare")
    if bool(args.source) != bool(args.cohort) or (args.metadata and not args.source):
        parser.error(
            "Provide --source and --cohort together. --metadata also requires --source."
        )
    root = args.run_dir.resolve()
    if (
        root == PROJECT
        or root in PROJECT.parents
        or (PROJECT in root.parents and PROJECT / "runs" not in root.parents)
    ):
        parser.error("--run-dir must be outside the project or a subdirectory of runs/")
    if not root.is_dir() and args.source is None:
        parser.error("Initialize a new run with prepare, --source, and --cohort")
    root.mkdir(parents=True, exist_ok=True)
    with coordinator_lock(root):
        if args.source:
            freeze(
                root,
                args.source.resolve(),
                args.metadata.resolve() if args.metadata else None,
                args.cohort,
            )
        cfg, cases = verify(root)
        if completed_dataset(root):
            print(json.dumps({"event": "already_complete", "run_dir": str(root)}))
            return 0
        if args.command == "prepare":
            prepare_initial(root, cfg, cases)
            progress(root, cfg, cases, *outcome_maps(root))
            return 0
        if not cases:
            advance(root, None)
            return 0
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            parser.error("Set OPENAI_API_KEY to run once or watch.")
        model = api("models/" + cfg["model"], key)
        save(
            root / "model_access_verification.json",
            {"checked_at": now(), "model_id": model["id"]},
        )
        failures = 0
        while True:
            try:
                if advance(root, key):
                    return 0
                if load(root / "status.json")["state"] == "needs_attention":
                    print(
                        json.dumps(
                            {
                                "event": "requires_attention",
                                "status_file": str(root / "status.json"),
                            }
                        )
                    )
                    return 1
                if args.command == "once":
                    return 0
                failures = 0
            except Exception as error:
                detail = redact(str(error), key)
                failures += 1
                save(
                    root / "logs/last_worker_error.json",
                    {
                        "at": now(),
                        "consecutive_errors": failures,
                        "error": detail,
                    },
                )
                print(
                    json.dumps({"event": "coordinator_error", "error": detail}),
                    flush=True,
                )
                if args.command == "once" or failures >= 5:
                    return 1
            time.sleep(max(60, args.interval or cfg["worker_interval_seconds"]))


if __name__ == "__main__":
    raise SystemExit(main())
