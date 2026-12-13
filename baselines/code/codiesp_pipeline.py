"""Extract cited diagnosis entries from CodiEsp and run the archived two-pass coder."""

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
import sys
from zipfile import ZipFile

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "external_validation/code")]
from mimic_label import MODEL, chat, coding, digest_file, execute

INDEX_SHA256 = "3664416225f56303c651e1899b931c99209284743e811cc2fdb8b615edf030ed"
EXTRACTION = (
    "Read this Spanish clinical case as a retrospective diagnosis coding input. "
    "Extract explicitly established diagnoses, symptoms that are clinically assessed, relevant comorbidities, "
    "and documented diagnosis-related status or complications. Exclude procedures, negative findings, "
    "negated or ruled-out diagnoses, and differential diagnoses not established in the case. "
    "Put the main diagnosis first, with other entries in order of first appearance. Deduplicate the same condition. "
    "Retain documented qualifiers such as subtype, site, acuity and laterality. "
    "For each entry return a concise English diagnosis phrase and an exact continuous verbatim Spanish quote "
    "that supports the entry. Quotes must be exact substrings of the supplied text. "
    "Do not supply codes. Return JSON with an entries array of objects with phrase and quote strings."
)


def load_documents(path):
    with ZipFile(path) as archive:
        documents = {
            PurePosixPath(name).stem: archive.read(name).decode("utf-8-sig")
            for name in archive.namelist()
            if "/test/text_files/" in name and name.endswith(".txt")
        }
    if not documents:
        raise ValueError("The archive contains no Spanish test documents.")
    return documents


def extract(client, document):
    request = {
        "model": MODEL,
        "reasoning_effort": "none",
        "max_completion_tokens": 4800,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "developer", "content": EXTRACTION}, {"role": "user", "content": document}],
    }
    best = []
    for _ in range(3):
        response = chat(client, request)
        if response.finish_reason != "stop":
            continue
        try:
            entries = json.loads(response.message.content)["entries"]
            valid = []
            for entry in entries:
                phrase, quote = entry["phrase"].strip(), entry["quote"].strip()
                if not phrase or not quote:
                    continue
                match = re.search(r"\s+".join(map(re.escape, quote.split())), document)
                if match:
                    valid.append({"phrase": phrase, "span": list(match.span())})
            if len(valid) == len(entries):
                return valid
            if len(valid) > len(best):
                best = valid
        except (TypeError, ValueError, KeyError):
            continue
    if best:
        return best
    raise ValueError("No diagnosis entry with a matching source quote")


def main(args):
    config = {
        "pinned_model": MODEL, "reason": "none", "icd_max_completion_tokens": 5000,
        "index_candidates_per_query": 10, "icd_database": str(args.index),
        "icd_database_sha256": digest_file(args.index),
    }
    if args.paper_replay and config["icd_database_sha256"] != INDEX_SHA256:
        raise ValueError("The terminology index differs from the published run.")
    prompts = {"first": args.first.read_text(encoding="utf-8-sig"), "context": args.context.read_text(encoding="utf-8-sig")}
    documents = load_documents(args.archive)
    if args.paper_replay and len(documents) != 250:
        raise ValueError("The published CodiEsp test run used 250 documents.")
    args.output.mkdir(exist_ok=True, parents=True)
    manifest = {
        "corpus": digest_file(args.archive), "index": config["icd_database_sha256"],
        "first": digest_file(args.first), "context": digest_file(args.context),
        "extractor": EXTRACTION, "model": MODEL,
    }
    stamp = args.output / "manifest.json"
    if stamp.exists():
        if json.loads(stamp.read_bytes()) != manifest:
            raise ValueError("This run directory contains different inputs.")
    else:
        stamp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    source = sorted(documents)[:args.limit] if args.limit else sorted(documents)
    with OpenAI(timeout=95, max_retries=3) as client:
        with sqlite3.connect(args.output / "results.sqlite") as db:
            db.execute("create table if not exists result(stage text,key text,value text,primary key(stage,key))")
            extractions = execute(db, "extract", {case: (extract, (client, documents[case])) for case in source}, args.workers)
            assert set(source) <= extractions.keys(), "Incomplete exact-quote extraction"
            jobs = {}
            for case in source:
                for index, entry in enumerate(extractions[case], 1):
                    item = {"hadm_id": case, "text": documents[case]}
                    jobs[f"{case}:{index}"] = (coding, (client, prompts, config, item, index, entry["phrase"]))
            for _ in range(3):
                results = execute(db, "coding", jobs, args.workers)
                if jobs.keys() <= results.keys():
                    break
            assert jobs.keys() <= results.keys(), "Incomplete coding"
    combined = {
        case: [entry | results[f"{case}:{index}"] for index, entry in enumerate(extractions[case], 1)]
        for case in source
    }
    filename = "pilot.json" if args.limit else "predictions.json"
    (args.output / filename).write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "index", "first", "context", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--paper-replay", action="store_true", help="Require the published index and test size")
    main(parser.parse_args())
