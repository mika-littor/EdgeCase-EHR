"""Prepare and collect the paper's full-report conclusion extractions."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

PROJECT = Path(__file__).resolve().parent
sys.path.insert(1, str(PROJECT.parent))
from zero_shot.pipeline import cloud
from zero_shot.pipeline.common import load, lock, rows, save, sha, text_sha, write_rows
from zero_shot.pipeline.predictions import read_cloud

from conclusion_labeling.articles import normalize_articles

MODEL = "gpt-6.2-sol"
PROMPTS = {
    "clinical-course": "clinical_course.txt",
    "novelty": "conclusion_hypothesis_labeling.txt",
}


def request(pmcid, article, mode, prompt, schema):
    benchmark = mode == "clinical-course"
    body = {
        "model": MODEL,
        "input": [
            {"role": role, "content": [{"type": "input_text", "text": content}]}
            for role, content in (
                ("developer", prompt),
                ("user", "<case_report>\n" + article + "\n</case_report>"),
            )
        ],
        "reasoning": {"effort": "medium"},
        "max_output_tokens": 8192,
        "store": False,
    }
    if benchmark:
        body["text"] = {
            "format": {
                "type": "json_schema",
                "name": "case_interpretive_findings",
                "schema": schema,
                "strict": True,
            }
        }
    return dict(custom_id=pmcid, method="POST", url=cloud.OPENAI_ENDPOINT, body=body)


def prepare(root, articles, mode):
    marker = root / "manifest.json"
    if marker.exists():
        raise ValueError("Choose a new --run-dir to prepare another extraction.")
    files = sorted(articles.rglob("*.article.json"))
    if not files:
        raise ValueError("Supply a directory with normalized *.article.json reports.")
    assets = [
        PROMPTS[mode],
        *(["clinical_course.json"] if mode == "clinical-course" else []),
    ]
    frozen = {}
    for name in assets:
        path = root / "prompts" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((PROJECT / "prompts" / name).read_bytes())
        frozen[name] = sha(path)
    prompt = (root / "prompts" / assets[0]).read_bytes().decode("utf-8")
    schema = load(root / "prompts" / assets[1]) if len(assets) == 2 else None
    sources, parts, batch, source_bytes = {}, [], [], 0

    def flush():
        file = root / "batches" / f"part_{len(parts) + 1:04d}" / "requests.jsonl"
        write_rows(file, batch)
        parts.append(
            dict(
                file=file.relative_to(root).as_posix(),
                sha256=sha(file),
                requests=len(batch),
                provider="openai",
                model=MODEL,
                effort="medium",
                task=mode,
                prompt_sha256=text_sha(prompt),
            )
        )
        batch.clear()

    for file in files:
        data = file.read_bytes()
        article = data.decode("utf-8")
        value = json.loads(article)
        pmcid = value["pmcid"]
        if not re.fullmatch(r"PMC[0-9]+", pmcid) or pmcid in sources:
            raise ValueError(f"Duplicate or invalid article PMCID: {pmcid}")
        if not any(
            block.get("text") and block.get("zone") == "body"
            for block in value["blocks"]
        ):
            raise ValueError(f"Article has no full body text: {pmcid}")
        if batch and (len(batch) >= 80 or source_bytes + len(data) > 6_000_000):
            flush()
            source_bytes = 0
        batch.append(request(pmcid, article, mode, prompt, schema))
        sources[pmcid] = text_sha(article)
        source_bytes += len(data)
    if batch:
        flush()
    save(
        marker,
        dict(
            mode=mode,
            completion_window="24h",
            prompts=frozen,
            sources=sources,
            parts=parts,
        ),
    )
    print(f"Prepared {len(sources)} report requests in {len(parts)} batches.")


def parse(part, cid, raw):
    # Reuse the transport and identity checks without using a forecast-task parser.
    result = read_cloud(part, cid, raw, parse_output=False)
    if not result["valid_output"]:
        return {**result, "pmcid": cid}
    mode = part["task"]
    evidence_key = "evidence" if mode == "clinical-course" else "source"
    try:
        value = json.loads(result["raw_text"])
        if mode == "clinical-course":
            if not isinstance(value, dict) or set(value) != {"findings"}:
                raise ValueError("Expected a findings object.")
            value = value["findings"]
        if not isinstance(value, list):
            raise ValueError("Expected a list of statements.")
        for item in value:
            if (
                not isinstance(item, dict)
                or set(item) != {"statement", evidence_key}
                or not isinstance(item["statement"], str)
                or not item["statement"].strip()
            ):
                raise ValueError("Invalid statement.")
            evidence = item[evidence_key]
            if (
                not isinstance(evidence, list)
                or not evidence
                or any(
                    not isinstance(quote, str) or not quote.strip()
                    for quote in evidence
                )
            ):
                raise ValueError("Invalid evidence list.")
    except ValueError:
        return dict(
            result, pmcid=cid, valid_output=False, failure="invalid_extraction_json"
        )
    return dict(result, pmcid=cid, findings=value)


def publish(root, manifest):
    findings, failures, warnings = [], [], []
    parts_collected = 0
    for part in manifest["parts"]:
        request_path = root / part["file"]
        folder = request_path.parent
        receipt = load(folder / "collected.json")
        if not receipt:
            continue
        output = folder / "predictions.jsonl"
        if (
            receipt["requests_sha256"] != part["sha256"]
            or sha(output) != receipt["sha256"][output.name]
        ):
            raise ValueError(f"Collection hash mismatch for {folder.name}.")
        parts_collected += 1
        for requested, row in zip(rows(request_path), rows(output), strict=True):
            cid = row["pmcid"]
            if requested["custom_id"] != cid:
                raise ValueError(f"Response identity mismatch for {cid}.")
            if not row["valid_output"]:
                failures.append(dict(pmcid=cid, failure=row["failure"]))
                continue
            article = requested["body"]["input"][1]["content"][0]["text"]
            payload = article.removeprefix("<case_report>\n").removesuffix(
                "\n</case_report>"
            )
            if text_sha(payload) != manifest["sources"][cid]:
                raise ValueError(f"Report hash differs for {cid}.")
            blocks = [block["text"] for block in json.loads(payload)["blocks"]]
            items = row["findings"]
            for number, item in enumerate(items, 1):
                for quote in item.get("evidence", item.get("source", [])):
                    if not any(
                        quote in block
                        or (
                            len(quote) > 2
                            and quote[0] == quote[-1] == '"'
                            and quote[1:-1] in block
                        )
                        for block in blocks
                    ):
                        warnings.append(dict(pmcid=cid, item=number, quote=quote))
            findings.append(
                dict(
                    pmcid=cid,
                    findings=items,
                    statements=[item["statement"] for item in items],
                )
            )
    dest = root / "results"
    target = dest / "findings.jsonl"
    write_rows(target, findings)
    write_rows(dest / "failures.jsonl", failures)
    write_rows(dest / "evidence_warnings.jsonl", warnings)
    done = parts_collected == len(manifest["parts"])
    totals = dict(
        batches_collected=parts_collected,
        complete=done and not failures,
        reports=len(manifest["sources"]),
        usable=len(findings),
        failures=len(failures),
        evidence_warnings=len(warnings),
        findings_sha256=sha(target),
    )
    save(dest / "manifest.json", totals)
    print(json.dumps(totals))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    normalize = commands.add_parser("normalize")
    for name in ("xml-manifest", "xml-root", "output-dir"):
        normalize.add_argument(f"--{name}", type=Path, required=True)
    normalize.add_argument("--cohort", type=Path)
    setup = commands.add_parser("prepare")
    setup.add_argument("--articles", type=Path, required=True)
    setup.add_argument("--mode", choices=PROMPTS, default="clinical-course")
    setup.add_argument("--run-dir", type=Path, required=True)
    for command in ("submit", "collect", "watch", "export"):
        sub = commands.add_parser(command)
        sub.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "normalize":
        count = normalize_articles(
            args.xml_manifest, args.xml_root, args.output_dir, args.cohort
        )
        print(f"Normalized {count} full reports.")
        return
    root = args.run_dir.resolve()
    if (
        root == PROJECT
        or root in PROJECT.parents
        or (PROJECT in root.parents and PROJECT / "runs" not in root.parents)
    ):
        parser.error("Choose an output directory such as runs/clinical-course.")
    if args.command == "prepare":
        root.mkdir(parents=True, exist_ok=True)
    elif not (root / "manifest.json").is_file():
        parser.error("Prepare the extraction before running this command.")
    with lock(root):
        if args.command == "prepare":
            prepare(root, args.articles, args.mode)
            return
        manifest = load(root / "manifest.json")
        for name, digest in manifest["prompts"].items():
            if sha(root / "prompts" / name) != digest:
                raise ValueError(f"Frozen prompt changed: {name}")
        for part in manifest["parts"]:
            if sha(root / part["file"]) != part["sha256"]:
                raise ValueError(f"Frozen request file changed: {part['file']}")
        if args.command == "export":
            publish(root, manifest)
            return
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            parser.error("Set OPENAI_API_KEY for Batch operations.")
        folders = [(root / part["file"]).parent for part in manifest["parts"]]
        while True:
            if args.command in {"collect", "watch"}:
                for part in manifest["parts"]:
                    cloud.collect(root, part, manifest, key, read_response=parse)
            if args.command in {"submit", "watch"}:
                for part, folder in zip(manifest["parts"], folders, strict=True):
                    if (folder / "submission.json").exists():
                        continue
                    if not cloud.submit(root, part, manifest, key):
                        break
            done = sum((folder / "collected.json").exists() for folder in folders)
            status = load(root / "results/manifest.json", {})
            if status.get("batches_collected") != done or args.command != "watch":
                status = publish(root, manifest)
            if done == len(folders):
                return int(not status["complete"])
            if args.command != "watch":
                return 0
            time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
