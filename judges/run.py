"""Run the paper's diagnosis and conclusion judges."""

import argparse
from contextlib import closing, contextmanager
import os
from pathlib import Path
import sys
import time

# Reuse the audited OpenAI Batch transport from the neighboring zero-shot sender.
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from zero_shot.pipeline.common import emit, now, save

from pipeline import batches, ledger, scoring
from pipeline.protocols import Judges, PROTOCOLS, SHORTLIST_MODELS, RECALL


@contextmanager
def coordinator_lock(root):
    with (root / "coordinator.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0, os.SEEK_END)
            if not handle.tell():
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError("Another coordinator owns this judge run.") from None
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another coordinator owns this judge run.") from None
        yield


def plan(db, root, judges):
    ledger.create_parts(db, root, judges, 1)
    ledger.prepare_pairs(db, judges)
    if judges.two_stage:
        ledger.create_parts(db, root, judges, 2)


def status(db, root, judges):
    stages = {
        str(stage): {"requests": total, "validated": resolved}
        for stage, total, resolved in db.execute(
            "SELECT stage,COUNT(*),COUNT(result) FROM jobs GROUP BY stage"
        )
    }
    pending = db.execute("SELECT COUNT(*) FROM parts WHERE collected=0").fetchone()[0]
    resolved = not db.execute(
        "SELECT 1 FROM jobs WHERE result IS NULL LIMIT 1"
    ).fetchone()
    paired = not judges.two_stage or ledger.meta(db, "pairs_prepared", False)
    complete = resolved and paired and pending == 0
    result = {
        "protocol": judges.name,
        "complete": complete,
        "updated_at": now(),
        "state": (
            "complete" if complete else "running" if pending else "requires_attention"
        ),
        "pending_shards": pending,
        "stages": stages,
    }
    save(root / "status.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "submit", "collect", "once", "watch", "evaluate")
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--protocol", choices=(*PROTOCOLS, "conclusions-pairwise"))
    parser.add_argument(
        "--forecasts",
        type=Path,
        help="Completed zero-shot run or JSONL of validated forecasts",
    )
    parser.add_argument(
        "--references", type=Path, help="Label bundle or reference CSV, JSON, or JSONL"
    )
    parser.add_argument(
        "--shortlist-model",
        choices=SHORTLIST_MODELS,
        help="Diagnosis shortlist model; default GPT-5.4",
    )
    parser.add_argument(
        "--settings", nargs="+", help="Optional model:effort filter when preparing"
    )
    parser.add_argument(
        "--interval", type=int, default=120, help="Watch polling interval in seconds"
    )
    args = parser.parse_args()
    setup = (
        args.protocol
        or args.forecasts
        or args.references
        or args.shortlist_model
        or args.settings
    )
    if args.command != "prepare" and setup:
        parser.error("Input selection applies to prepare")
    if (
        args.command == "prepare"
        and setup
        and not (args.protocol and args.forecasts and args.references)
    ):
        parser.error("Provide --protocol, --forecasts, and --references together")
    if args.shortlist_model and args.protocol != "diagnosis":
        parser.error("--shortlist-model applies to the diagnosis protocol")
    root = args.run_dir.resolve()
    project = ledger.PROJECT
    if (
        root == project
        or root in project.parents
        or (project in root.parents and project / "runs" not in root.parents)
    ):
        parser.error("--run-dir must be outside the project or a subdirectory of runs/")
    if args.command == "prepare" and args.protocol:
        root.mkdir(parents=True, exist_ok=True)
    elif not (root / "judge.sqlite3").is_file():
        parser.error("Prepare the run with your forecast and reference paths first.")

    with coordinator_lock(root), closing(ledger.connect(root)) as db:
        if args.command == "prepare" and args.protocol:
            protocol = args.protocol
            if protocol == "conclusions-pairwise":
                protocol = "conclusions"
            elif protocol == "conclusions":
                protocol = (ledger.meta(db, "config") or {}).get("protocol", RECALL)
                if protocol not in ("conclusions", RECALL):
                    parser.error("This directory already belongs to a different judge.")
            config = ledger.freeze(
                db,
                root,
                args.forecasts.resolve(),
                args.references.resolve(),
                protocol,
                args.shortlist_model or "gpt-5.4",
                args.settings,
            )
        else:
            config = ledger.verify(db, root)
        judges = Judges(root, config)
        if args.command in {"prepare", "evaluate"}:
            plan(db, root, judges)
            progress = status(db, root, judges)
            if progress["complete"] or args.command == "evaluate":
                scoring.publish(db, root, judges, progress["complete"])
            emit("judge_progress", **progress)
            return 0
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        while True:
            parts = batches.pending_parts(db)
            work = args.command != "collect" or any(
                ((root / part["file"]).parent / "submission.json").exists()
                for part in parts
            )
            if parts and work and not key:
                parser.error("Set OPENAI_API_KEY to submit or collect judges.")
            if args.command in {"collect", "once", "watch"}:
                for part in parts:
                    batches.collect(db, root, judges, part, key)
            plan(db, root, judges)
            if args.command != "collect" and batches.pending_parts(db):
                if not key:
                    parser.error("Set OPENAI_API_KEY to submit judges.")
                batches.submit_batches(db, root, config, key)
            progress = status(db, root, judges)
            emit("judge_progress", **progress)
            if progress["complete"] or progress["state"] == "requires_attention":
                scoring.publish(db, root, judges, progress["complete"])
                return int(not progress["complete"])
            if args.command != "watch":
                return 0
            time.sleep(max(60, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
