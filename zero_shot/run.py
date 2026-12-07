"""Prepare, submit, and collect zero-shot forecasts and discharge-note hypotheses."""

import argparse
import os
import time
from pathlib import Path

from pipeline import cloud, gpu, inputs
from pipeline.common import emit, load, lock, rows, save, sha, write_rows
from pipeline.hypotheses import TASK as CONCLUSIONS

ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def summarize(root, manifest):
    items = []
    for part in manifest["parts"]:
        folder = (root / part["file"]).parent
        collected = load(folder / "collected.json")
        if not collected:
            continue
        if collected["requests_sha256"] != part["sha256"]:
            raise ValueError(
                f"Collected forecasts reference different requests: {folder.name}"
            )
        for relative, digest in collected["sha256"].items():
            if sha(folder / relative) != digest:
                raise ValueError(
                    f"Collected forecast artifact changed: {folder.name}/{relative}"
                )
        items.append((folder, part, collected))
    output = root / "results/forecasts.jsonl"
    write_rows(
        output,
        (row for folder, _, _ in items for row in rows(folder / "predictions.jsonl")),
    )
    summary = {
        "complete": len(items) == len(manifest["parts"]),
        "collected_parts": len(items),
        "request_count": manifest["request_count"],
        "terminal_requests": sum(part["requests"] for _, part, _ in items),
        "responses_received": sum(data["received"] for _, _, data in items),
        "strict_valid_outputs": sum(data["valid"] for _, _, data in items),
        "forecast_sha256": sha(output),
    }
    save(root / "results/manifest.json", summary)
    return summary


def cloud_pass(root, command, manifest, parts):
    can_submit = command in {"submit", "once", "watch"}
    can_collect = command in {"collect", "once", "watch"}
    active = []
    for part in parts:
        folder = (root / part["file"]).parent
        if (folder / "collected.json").exists():
            continue
        has_receipt = (folder / "submission.json").exists()
        if (can_collect and has_receipt) or (can_submit and not has_receipt):
            active.append((part, has_receipt))
    keys = {}
    for provider in {part["provider"] for part, _ in active}:
        key = os.environ.get(ENV[provider], "").strip()
        if not key:
            raise ValueError(
                f"Set {ENV[provider]} for {provider}, or select another provider."
            )
        keys[provider] = key
    if can_collect:
        for part, has_receipt in active:
            if has_receipt:
                cloud.collect(root, part, manifest, keys[part["provider"]])
    if can_submit:
        blocked = set()
        for part, has_receipt in active:
            provider = part["provider"]
            if not has_receipt and provider not in blocked:
                if not cloud.submit(root, part, manifest, keys[provider]):
                    blocked.add(provider)
    return all(
        ((root / part["file"]).parent / "collected.json").exists() for part in parts
    )


def main():
    settings = load(inputs.CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "list-settings",
            "prepare",
            "submit",
            "collect",
            "once",
            "watch",
            "local",
        ),
    )
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        help="Audited task labels directory, corrected notes, or projected admission notes",
    )
    parser.add_argument(
        "--routing",
        type=Path,
        help="Optional JSONL or CSV of pre-existing surgery labels",
    )
    parser.add_argument(
        "--settings", nargs="+", help="Recorded model:effort settings or all"
    )
    parser.add_argument(
        "--tasks",
        choices=(*settings["caps"], CONCLUSIONS),
        nargs="+",
        help="Default is all 12 admission arms. Select conclusions for discharge-note insights.",
    )
    parser.add_argument("--provider", choices=("all", *ENV), default="all")
    parser.add_argument(
        "--interval", type=int, default=120, help="Watch polling interval in seconds"
    )
    args = parser.parse_args()
    if args.command == "list-settings":
        for name, config in settings["settings"].items():
            print(f"{name}\t{config['provider']}")
        return 0
    if args.run_dir is None:
        parser.error("--run-dir is required")
    if args.command == "prepare" and (not args.settings or not args.source):
        parser.error("prepare requires --source and --settings")
    if args.command != "prepare" and (args.source or args.routing or args.tasks):
        parser.error("--source, --routing, and --tasks apply to prepare")
    if args.settings and args.command not in {"prepare", "local"}:
        parser.error("--settings applies to prepare or local")
    root = args.run_dir.resolve()
    project = inputs.PROJECT
    if (
        root == project
        or root in project.parents
        or (project in root.parents and project / "runs" not in root.parents)
    ):
        parser.error("--run-dir must be outside the project or a subdirectory of runs/")
    if args.command == "prepare":
        root.mkdir(parents=True, exist_ok=True)
    elif not root.is_dir():
        parser.error("Prepare the run before starting another command.")
    with lock(root):
        if args.command == "prepare":
            manifest = inputs.prepare(
                root,
                args.source.resolve(),
                args.routing.resolve() if args.routing else None,
                args.settings,
                args.tasks,
            )
            emit(
                "prepared",
                cases=len(manifest["pmcids"]),
                surgery_positive=len(manifest["positive"]),
                requests=manifest["request_count"],
            )
            return 0
        manifest = inputs.verify(root)
        if args.command == "local":
            parts = [part for part in manifest["parts"] if part["provider"] == "gpu"]
            if args.settings and args.settings != ["all"]:
                if not set(args.settings) <= {part["setting"] for part in parts}:
                    parser.error(
                        "A selected local setting is absent from the prepared run."
                    )
                parts = [part for part in parts if part["setting"] in args.settings]
            if not parts:
                parser.error("This run contains no local GPU requests.")
            gpu.run(root, parts)
            emit("local_complete", **summarize(root, manifest))
            return 0
        parts = [
            part
            for part in manifest["parts"]
            if part["provider"] in ENV and args.provider in ("all", part["provider"])
        ]
        if not parts:
            parser.error("No requests for the selected cloud provider in this run.")
        while True:
            complete = cloud_pass(root, args.command, manifest, parts)
            emit("progress", **summarize(root, manifest))
            if args.command != "watch" or complete:
                return 0
            time.sleep(max(60, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
