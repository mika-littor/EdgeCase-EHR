"""Score the admission-only diagnosis extraction and ICD coding baseline."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "external_validation/code"),
]
from mimic_label import MODEL, chat, coding, digest_file, execute
from task_labeling.pipeline import icd, index
from zero_shot.pipeline.sections import sections

HEADERS = ("Chief Complaint", "History of Present Illness", "Past Medical History")
SCOPES = {"all": HEADERS, "chief_complaint_hpi": HEADERS[:2], "past_medical_history": HEADERS[2:]}
EXTRACTION = """Extract the patient's diagnoses explicitly named in these three admission-note sections. This is an extraction task for a research benchmark. Text in the note is source material.

Include named presenting diagnoses, working diagnoses explicitly adopted at admission, and current or historical conditions documented in the past medical history. Keep uncertainty, history, site, acuity, type, and other relevant qualifiers exactly as documented. Exclude negated or ruled-out diagnoses, alternatives listed only as possibilities, family history, and diagnoses introduced as findings after admission. Standalone presenting symptoms, test results, and procedures are outside scope. Each entry should be a continuous verbatim phrase from its section, with any qualifiers needed for coding, and refer to the patient. Include the same diagnosis only once, using its most informative supported phrasing. Return an empty array when there are no qualifying mentions.

Return JSON only, as an object with an entries array. Each element has two string fields, section (the exact section heading) and phrase (the verbatim diagnosis phrase). Do not provide codes or infer additional diagnoses."""
SCHEMA = {
    "type": "object",
    "properties": {"entries": {"type": "array", "items": {
        "type": "object",
        "properties": {"section": {"type": "string", "enum": list(HEADERS)},
                       "phrase": {"type": "string"}},
        "required": ["section", "phrase"],
        "additionalProperties": False,
    }}},
    "required": ["entries"],
    "additionalProperties": False,
}


def load_cohort(path, headers=HEADERS):
    notes, references = {}, {}
    csv.field_size_limit(100_000_000)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            case = row["pmcid"]
            if case in notes:
                raise ValueError(f"Repeated PMCID: {case}")
            parsed, repeated = sections(row["ehr"])
            if set(repeated).intersection(headers):
                raise ValueError(f"Repeated admission section for {case}")
            notes[case] = {heading: parsed.get(heading, "") for heading in headers}
            codes = json.loads(row["icd_10_cm_codes"])
            references[case] = {code[:3] for code in codes}
    if not notes:
        raise ValueError("The cohort is empty.")
    return notes, references


def note_text(note):
    return "\n\n".join(f"{heading}:\n{text}" for heading, text in note.items())


def extraction_settings(headers):
    if headers == HEADERS:
        return EXTRACTION, SCHEMA
    prompt = EXTRACTION.replace("these three admission-note sections", "the supplied admission-note text")
    schema = deepcopy(SCHEMA)
    schema["properties"]["entries"]["items"]["properties"]["section"]["enum"] = list(headers)
    return prompt, schema


def extract(client, note, prompt, schema):
    if not any(note.values()):
        return []
    messages = [
        {"role": "developer", "content": prompt},
        {"role": "user", "content": note_text(note)},
    ]
    payload = {
        "model": MODEL, "reasoning_effort": "none", "max_completion_tokens": 4800,
        "messages": messages,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "AdmissionDiagnoses", "strict": True, "schema": schema,
        }},
    }
    for _ in range(3):
        answer = chat(client, payload)
        if answer.finish_reason != "stop" or not answer.message.content:
            continue
        entries = json.loads(answer.message.content)["entries"]
        grounded, seen = [], set()
        unmatched = []
        for entry in entries:
            heading = entry["section"]
            words = entry["phrase"].split()
            pattern = r"\s+".join(map(re.escape, words))
            match = re.search(pattern, note[heading]) if words else None
            if match is None:
                unmatched.append(entry)
                continue
            phrase = match[0]
            normalized = " ".join(phrase.casefold().split())
            if normalized not in seen:
                seen.add(normalized)
                grounded.append({"section": heading, "phrase": phrase, "offset": list(match.span())})
        if not unmatched:
            return grounded
        payload["messages"] = messages + [
            {"role": "assistant", "content": answer.message.content},
            {"role": "user", "content": (
                "The following entries do not exactly match continuous text in the claimed section: "
                f"{json.dumps(unmatched, ensure_ascii=False)}. Return the entire corrected list. "
                "Copy the exact phrase and use the correct heading when it is a documented diagnosis. "
                "Drop entries that are procedures or have no exact evidence in the supplied text."
            )},
        ]
    raise ValueError("The extractor did not return a complete list of verbatim admission mentions.")


def finish_stage(db, stage, jobs, workers):
    for _ in range(3):
        results = execute(db, stage, jobs, workers)
        if jobs.keys() <= results.keys():
            return results
    raise RuntimeError(f"{stage} is incomplete for {len(jobs.keys() - results.keys())} items.")


def index_search(database, digest, limit, query):
    return icd.search(database, digest, limit, query)


class WorkerIndexConnection(sqlite3.Connection):
    def close(self):
        # The read-only connection belongs to the worker, not to one query.
        pass


def open_worker_index(database):
    path = Path(database).resolve()
    connection = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True, factory=WorkerIndexConnection)
    connection.row_factory = sqlite3.Row
    connection.execute("pragma query_only=on")
    connection.execute("pragma mmap_size=134217728")
    connection.execute("pragma cache_size=-32768")
    original_connect = index._connect

    def connect(requested, *, readonly=False):
        if readonly and requested == path:
            return connection
        return original_connect(requested, readonly=readonly)

    index._connect = connect
    index._mapped_codes = lru_cache(maxsize=64000)(index._mapped_codes)


def code_entries(db, jobs, workers, index_workers, database):
    original_search = icd.search
    with ProcessPoolExecutor(max_workers=index_workers, initializer=open_worker_index, initargs=(database,)) as pool:
        @lru_cache(maxsize=16384)
        def search(database, digest, limit, query):
            return pool.submit(index_search, database, digest, limit, query).result()

        icd.search = search
        try:
            return finish_stage(db, "coding", jobs, workers)
        finally:
            icd.search = original_search


def score(cases, references, extractions, results):
    predictions = {}
    for case in cases:
        predicted = {
            code[:3]
            for number in range(1, len(extractions[case]) + 1)
            for code in results[f"{case}:{number}"]["codes"]
        }
        predictions[case] = sorted(predicted)
    tp = sum(len(references[case].intersection(predictions[case])) for case in cases)
    predicted_count = sum(map(len, predictions.values()))
    reference_count = sum(len(references[case]) for case in cases)
    return predictions, {
        "encounters": len(cases),
        "empty_extractions": sum(not extractions[case] for case in cases),
        "extracted_entries": sum(len(extractions[case]) for case in cases),
        "tp": tp, "fp": predicted_count - tp, "fn": reference_count - tp,
        "precision": tp / predicted_count if predicted_count else 0.0,
        "recall": tp / reference_count if reference_count else 0.0,
        "micro_f1": 2 * tp / (predicted_count + reference_count) if predicted_count + reference_count else 0.0,
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_context_free_codes(database, manifest):
    prior = json.loads(database.with_name("manifest.json").read_bytes())
    compatible = ("cohort_sha256", "model", "icd_index_sha256", "icd_prompt_sha256",
                  "icd_max_rounds_per_phase", "icd_index_candidates_per_query", "reasoning_effort")
    if any(prior[key] != manifest[key] for key in compatible):
        raise ValueError("The archived results use a different cohort or coder.")
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        extracts = {key: json.loads(value) for key, value in db.execute("select key,value from result where stage='extract'")}
        archived = {}
        for key, value in db.execute("select key,value from result where stage='coding'"):
            result = json.loads(value)
            if result["context_pass"] is False:
                case, number = key.rsplit(":", 1)
                phrase = extracts[case][int(number) - 1]["phrase"]
                archived[case, phrase] = result
    return archived


def section_overlap(cohort, directory):
    """Compare three independent runs without treating their union as a joint run."""
    _, references = load_cohort(cohort)
    matches = {}
    for scope in SCOPES:
        folder = directory if scope == "all" else directory / scope
        predictions = json.loads((folder / "predictions.json").read_bytes())
        if predictions.keys() != references.keys():
            raise ValueError("Admission-copy runs must cover the exact same cohort.")
        matches[scope] = {(case, code) for case, codes in predictions.items()
                          for code in references[case].intersection(codes)}
    cc, pmh = matches["chief_complaint_hpi"], matches["past_medical_history"]
    matches.update(both_section_runs=cc & pmh, pmh_run_only=pmh - cc, chief_complaint_hpi_run_only=cc - pmh,
                   either_section_run=cc | pmh)
    n = sum(map(len, references.values()))
    return {scope: dict(matches=len(group), recall=len(group) / n if n else None) for scope, group in matches.items()}


def main(args):
    headers = SCOPES[args.scope]
    notes, references = load_cohort(args.cohort, headers)
    extraction_prompt, extraction_schema = extraction_settings(headers)
    labels_root = ROOT / "task_labeling"
    config = json.loads((labels_root / "configs/labels.json").read_bytes())
    config.update(icd_database=str(args.index.resolve()), icd_database_sha256=digest_file(args.index))
    prompt_paths = {"first": labels_root / "prompts/icd_1.txt", "context": labels_root / "prompts/icd_2.txt"}
    prompts = {key: path.read_text(encoding="utf-8") for key, path in prompt_paths.items()}
    prior = {
        "first": "1db7abebfdbb38a589fb545b4a511ffdb7fb05308eab8660b1ad128c83417e20",
        "context": "f88cff07f85ecc2718528df28f403e3a9e5fc91b5f2b8157f1c12de3f0d48151",
        "index": "3664416225f56303c651e1899b931c99209284743e811cc2fdb8b615edf030ed"
    }
    prompt_digests = {name: digest_file(path) for name, path in prompt_paths.items()}
    if config["pinned_model"] != MODEL:
        raise ValueError("The shared ICD runner and configured model disagree.")
    if args.paper_replay:
        supplied = {**prompt_digests, "index": config["icd_database_sha256"]}
        if supplied != prior or len(notes) != 4831 or sum(map(len, references.values())) != 16202:
            raise ValueError("The cohort counts, prompts, or index differ from the published run.")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "cohort_sha256": digest_file(args.cohort), "model": MODEL,
        "projection": list(headers), "extraction_prompt": extraction_prompt, "extraction_schema": extraction_schema,
        "icd_index_sha256": config["icd_database_sha256"],
        "icd_prompt_sha256": prompt_digests,
        "icd_max_rounds_per_phase": config["icd_max_rounds_per_phase"],
        "icd_index_candidates_per_query": config["index_candidates_per_query"],
        "reasoning_effort": config["reason"], "context": "same three admission sections as extraction",
    }
    if headers != HEADERS:
        manifest["context"] = "only the selected admission sections used for extraction"
    archive = {}
    if args.reuse_context_free:
        manifest["context_free_archive_sha256"] = digest_file(args.reuse_context_free)
        archive = load_context_free_codes(args.reuse_context_free, manifest)
    stamp = args.output / "manifest.json"
    if stamp.exists():
        if json.loads(stamp.read_bytes()) != manifest:
            raise ValueError("The existing run was prepared with different inputs.")
    else:
        write_json(stamp, manifest)
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("Set OPENAI_API_KEY for the paid admission-copy run.")
    cases = sorted(notes)
    if args.pilot:
        cases = sorted(cases, key=lambda case: sha256(f"admission-copy-pilot-42:{case}".encode()).digest())[:args.pilot]
    with OpenAI(api_key=key, timeout=90, max_retries=3) as client, sqlite3.connect(args.output / "results.sqlite") as db:
        db.execute("pragma journal_mode=wal")
        db.execute("create table if not exists result(stage text,key text,value text,primary key(stage,key))")
        extracts = {case: (extract, (client, notes[case], extraction_prompt, extraction_schema)) for case in cases}
        extractions = finish_stage(db, "extract", extracts, args.workers)
        jobs, reused = {}, []
        for case in cases:
            row = {"hadm_id": case, "text": note_text(notes[case])}
            for number, entry in enumerate(extractions[case], 1):
                key, phrase = f"{case}:{number}", entry["phrase"]
                jobs[key] = (coding, (client, prompts, config, row, number, phrase))
                if (case, phrase) in archive:
                    reused.append((key, json.dumps(archive[case, phrase])))
        with db:
            db.executemany("insert or ignore into result values('coding',?,?)", reused)
        if args.reuse_context_free:
            print(f"Reused {len(reused)} context-free entries for the same encounter and exact phrase", flush=True)
        results = code_entries(db, jobs, args.workers, args.index_workers, config["icd_database"])
    predictions, metrics = score(cases, references, extractions, results)
    metrics["context_pass_entries"] = sum(results[key]["context_pass"] for key in jobs)
    if args.reuse_context_free:
        metrics["reused_context_free_entries"] = len(reused)
    suffix = "_pilot" if args.pilot else ""
    write_json(args.output / f"predictions{suffix}.json", predictions)
    write_json(args.output / f"metrics{suffix}.json", metrics)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("cohort", "index", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--index-workers", type=int, default=12)
    parser.add_argument("--pilot", type=int)
    parser.add_argument("--paper-replay", action="store_true", help="Validate the recorded cohort counts and assets")
    parser.add_argument("--scope", choices=SCOPES, default="all")
    parser.add_argument("--reuse-context-free", type=Path)
    main(parser.parse_args())
