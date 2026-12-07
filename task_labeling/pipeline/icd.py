"""Run the two-phase, tool-backed ICD-10-CM labeling protocol."""

import copy
import json
from functools import lru_cache
from pathlib import Path

from . import batch
from .common import load, now, rows, save
from .icd_contract import SCHEMA, TOOL, norm, validate
from .index import search_candidates
from .scalars import CHAT_ENDPOINT


def groups(root):
    return [(path, load(path)) for path in sorted((root / "icd_states").glob("*.json"))]


def initialize(root, config, items):
    prompt = (root / "prompts/icd_1.txt").read_text(encoding="utf-8")
    size = config["batch_max_requests"]
    for offset in range(0, len(items), size):
        model_prefix = config["pinned_model"].split("-2026-", 1)[0].replace(".", "")
        path = root / "icd_states" / f"{model_prefix}_{offset // size:04d}.json"
        if path.exists():
            continue
        diagnoses = [
            {
                "id": item["id"],
                "input": item,
                "phase": "baseline",
                "round": 1,
                "failures": 0,
                "complete": False,
                "attention": False,
                "queries": [],
                "observed": [],
                "blocked_queries": [],
                "messages": [
                    {"role": "developer", "content": prompt},
                    {"role": "user", "content": item["diagnosis"]},
                ],
            }
            for item in items[offset : offset + size]
        ]
        save(path, {"revision": 1, "applied_batches": [], "diagnoses": diagnoses})


@lru_cache(maxsize=8192)
def search(database, digest, limit, query):
    # The database digest isolates cached results across different index snapshots.
    return [
        {
            "icd_code": row["code"],
            "icd_description": row["icd_description"],
            "source": row.get("source"),
            "matched_term": row.get("matched_term"),
            "snomed_preferred_term": row.get("preferred_term"),
            "map_group": row.get("map_group"),
            "mapping_is_conditional": row.get("mapping_is_conditional", False),
            "map_rule": row.get("map_rule"),
        }
        for row in search_candidates(Path(database), query, limit=limit)
    ]


def context_text(state, selection, note):
    item = state["input"]
    return (
        f'TARGET HOSPITALIZATION DIAGNOSIS\nNumber: {item["diagnosis_number"]}\nText: {item["diagnosis"]}\n\n'
        f"FIRST-PASS LOW-CONFIDENCE SELECTION\n{json.dumps(selection, ensure_ascii=False, indent=2)}\n\n"
        f"FIRST-PASS INDEX QUERIES ALREADY TRIED\nDo not repeat any of these queries in the contextual pass:\n"
        f'{json.dumps(state["queries"], ensure_ascii=False, indent=2)}\n\n'
        f'BEGIN FULL EHR CONTEXT\n{note["ehr"]}\nEND FULL EHR CONTEXT'
    )


def apply_turn(state, response, note, config, context_prompt):
    if not response["valid"]:
        raise ValueError(f"ICD turn is {response['status']}")
    message = response["message"]
    calls = message.get("tool_calls") or []
    if calls:
        if response["finish_reason"] != "tool_calls":
            raise ValueError(
                "An ICD tool request finished with a different response type."
            )
        replies, queries, observed, blocked = [], [], [], []
        seen_call_ids = set()
        used = {norm(q) for q in state.get("baseline_queries", []) + state["queries"]}
        for call in calls:
            if (
                call["id"] in seen_call_ids
                or call["function"]["name"] != "search_local_magic_index"
            ):
                raise ValueError("Unexpected or duplicate ICD tool call.")
            seen_call_ids.add(call["id"])
            query = json.loads(call["function"]["arguments"])["query"].strip()
            if not norm(query):
                raise ValueError("An ICD index search needs a nonempty query.")
            if norm(query) in used:
                result = {
                    "error": "This query was already tried earlier for this diagnosis. Formulate a genuinely different query.",
                    "candidates": [],
                }
                blocked.append(query)
            else:
                result = search(
                    config["icd_database"],
                    config["icd_database_sha256"],
                    config["index_candidates_per_query"],
                    query,
                )
                used.add(norm(query))
                queries.append(query)
                observed.extend(result)
            replies.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
        state["messages"].append(
            {
                key: value
                for key, value in message.items()
                if key in {"role", "content", "tool_calls"}
            }
        )
        state["messages"].extend(replies)
        state["queries"].extend(queries)
        state["observed"].extend(observed)
        state["blocked_queries"].extend(blocked)
        state["round"] += 1
    else:
        if not state["queries"] or response["finish_reason"] != "stop":
            raise ValueError(
                "An ICD selection requires a completed response and preceding index search in this phase."
            )
        selection = validate(json.loads(message["content"]), state["observed"])
        state["selection"] = selection
        if state["phase"] == "baseline":
            state["baseline"] = selection
            state["baseline_queries"] = list(state["queries"])
            state["baseline_observed"] = list(state["observed"])
            state["baseline_blocked_queries"] = list(state["blocked_queries"])
        if state["phase"] == "baseline" and selection["overall_confidence"] == "low":
            context = context_text(state, selection, note)
            state.update(
                phase="context",
                round=1,
                failures=0,
                queries=[],
                observed=[],
                blocked_queries=[],
                messages=[
                    {"role": "developer", "content": context_prompt},
                    {"role": "user", "content": context},
                ],
            )
        else:
            state["complete"] = True
    state.setdefault("response_history", []).append(
        {
            key: response.get(key)
            for key in ("part", "batch_id", "response_model", "usage", "finish_reason")
        }
    )


def request(config, state):
    item = state["input"]
    cid = (
        f'icd::{state["id"]}::{state["phase"]}::r{state["round"]}::a{state["failures"]}'
    )
    body = {
        "model": config["pinned_model"],
        "reasoning_effort": config["reason"],
        "max_completion_tokens": config["icd_max_completion_tokens"],
        "messages": state["messages"],
        "tools": [TOOL],
        "parallel_tool_calls": True,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "ICDSelection", "strict": True, "schema": SCHEMA},
        },
    }
    return (
        {"custom_id": cid, "method": "POST", "url": CHAT_ENDPOINT, "body": body},
        {
            "custom_id": cid,
            "diagnosis_id": state["id"],
            "pmcid": item["pmcid"],
            "phase": state["phase"],
            "round": state["round"],
            "ehr_sha256": item["ehr_sha256"],
        },
    )


def advance(root, config, notes, items):
    if "icd" not in config["tasks"]:
        return
    initialize(root, config, items)
    by_case = {note["pmcid"]: note for note in notes}
    context_prompt = (root / "prompts/icd_2.txt").read_text(encoding="utf-8")
    all_jobs = batch.manifests(root)
    for path, group in groups(root):
        jobs = [
            (folder, meta) for folder, meta in all_jobs if meta["group"] == path.name
        ]
        states = {state["id"]: state for state in group["diagnoses"]}
        pending = False
        for folder, _ in jobs:
            if folder.name in group["applied_batches"]:
                continue
            if not (folder / "collected.json").exists():
                pending = True
                continue
            for response in rows(folder / "parsed.jsonl"):
                state = states[response["diagnosis_id"]]
                note = by_case[state["input"]["pmcid"]]
                if (
                    (response["phase"], response["round"])
                    != (state["phase"], state["round"])
                    or response["ehr_sha256"] != note["ehr_sha256"]
                    or state["complete"]
                    or state["attention"]
                ):
                    raise ValueError(
                        f"An ICD response is out of sequence: {state['id']}"
                    )
                updated = copy.deepcopy(state)
                try:
                    apply_turn(updated, response, note, config, context_prompt)
                except (
                    ValueError,
                    AssertionError,
                    KeyError,
                    TypeError,
                    AttributeError,
                ) as error:
                    state["failures"] += 1
                    state.setdefault("errors", []).append(
                        {"at": now(), "part": folder.name, "error": str(error)}
                    )
                    if (not response["valid"] and not response["retryable"]) or state[
                        "failures"
                    ] > config["max_recovery_attempts"]:
                        state["attention"] = True
                else:
                    states[state["id"]] = updated
                    if updated["round"] > config["icd_max_rounds_per_phase"]:
                        updated["attention"] = True
                        updated.setdefault("errors", []).append(
                            {"error": "The ICD phase exceeded its round limit."}
                        )
            group["diagnoses"] = list(states.values())
            group["applied_batches"].append(folder.name)
            group["revision"] += 1
            save(path, group)
        if not pending:
            next_turns = [
                request(config, state)
                for state in states.values()
                if not state["complete"] and not state["attention"]
            ]
            batch.prepare(
                root,
                config,
                "icd",
                next_turns,
                f'rev{group["revision"]}',
                group=path.name,
            )
