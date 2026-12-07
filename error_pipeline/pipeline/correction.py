"""Validate the corrector's finding decisions, evidence, and proposed edit groups."""

import json

from .detection import report_for
from .patches import apply_patches, overlap, quote_present
from .schemas import CORRECTION_SCHEMA, contract
from .sections import normalize, section_spans


def validate_correction(record, response):
    original = record["generated_ehr"]
    result = {
        "pmcid": record["pmcid"],
        "correction_response": response,
        "correction_status": "not_requested",
        "valid_groups": [],
        "invalid_groups": [],
        "candidate_ehr": original,
    }
    if response is None:
        return result
    if response["request_status"] != "success":
        result["correction_status"] = response["request_status"]
        return result
    try:
        payload = json.loads(response["text"])
        contract(payload, CORRECTION_SCHEMA)
        findings = {f["finding_id"]: f for f in report_for(record)["findings"]}
        decisions = payload["finding_decisions"]
        if len(decisions) != len(findings) or {
            d["finding_id"] for d in decisions
        } != set(findings):
            raise ValueError("Missing, duplicate, or unexpected finding decisions")
        decisions = {d["finding_id"]: d for d in decisions}
        groups = payload["correction_groups"]
        if any(not g["group_id"].strip() for g in groups) or len(
            {g["group_id"] for g in groups}
        ) != len(groups):
            raise ValueError("Empty or duplicate group IDs")
        used = [fid for g in groups for fid in g["finding_ids"]]
        if len(used) != len(set(used)) or set(used) != {
            f for f, d in decisions.items() if d["decision"] == "CORRECT"
        }:
            raise ValueError("Correction groups do not cover exactly CORRECT findings")
        result["correction_payload"] = payload
        result["correction_status"] = "valid"
        consensus = set(report_for(record)["consensus_sections"])
        for group in groups:
            try:
                if not group["finding_ids"] or not group["edits"]:
                    raise ValueError("Empty correction group")
                if not group["source_quotes"] or any(
                    not quote_present(q, record["case_report"])
                    for q in group["source_quotes"]
                ):
                    raise ValueError("Missing or inexact source quotation")
                patches, anchors, changed_sections = [], set(), set()
                placement = any(
                    findings[fid]["description"].startswith("[SECTION_ASSIGNMENT]")
                    for fid in group["finding_ids"]
                )
                for edit in group["edits"]:
                    section = normalize(edit["section"])
                    anchor = edit["anchor"]
                    matches = [
                        span for span in section_spans(original) if span[0] == section
                    ]
                    if len(matches) != 1:
                        raise ValueError("Missing or duplicate section")
                    _, start, header_end, end = matches[0]
                    body = original[start:end]
                    if not anchor or body.count(anchor) != 1:
                        raise ValueError("Anchor not exact and unique")
                    if (section, anchor) in anchors:
                        raise ValueError("Repeated anchor")
                    anchors.add((section, anchor))
                    changed_sections.add(section)
                    if section not in consensus and not placement:
                        raise ValueError(
                            "Unreported section edit without relocation finding"
                        )
                    at = start + body.index(anchor)
                    if edit["action"] == "REPLACE":
                        if at < header_end:
                            raise ValueError("Cannot replace section header")
                        patch = {
                            "start": at,
                            "end": at + len(anchor),
                            "text": edit["text"],
                            "section": section,
                        }
                    else:
                        insertion = at + len(anchor)
                        if insertion < header_end:
                            raise ValueError("Cannot insert within section header")
                        patch = {
                            "start": insertion,
                            "end": insertion,
                            "text": edit["text"],
                            "section": section,
                        }
                    if original[patch["start"] : patch["end"]] == patch["text"]:
                        raise ValueError("No-op edit")
                    patches.append(patch)
                if not changed_sections & consensus:
                    raise ValueError("No affected consensus section")
                candidate = apply_patches(original, patches)
                if candidate == original:
                    raise ValueError("No-op group")
                result["valid_groups"].append(group | {"resolved_patches": patches})
            except ValueError as error:
                result["invalid_groups"].append(
                    {"group_id": group["group_id"], "reason": str(error)}
                )
        conflicts = set()
        valid = result["valid_groups"]
        for i, a in enumerate(valid):
            for b in valid[i + 1 :]:
                if any(
                    overlap(p, q)
                    for p in a["resolved_patches"]
                    for q in b["resolved_patches"]
                ):
                    conflicts.update([a["group_id"], b["group_id"]])
        result["invalid_groups"].extend(
            {"group_id": gid, "reason": "Cross-group overlap/dependency"}
            for gid in sorted(conflicts)
        )
        result["valid_groups"] = [g for g in valid if g["group_id"] not in conflicts]
        result["candidate_ehr"] = apply_patches(
            original, [p for g in result["valid_groups"] for p in g["resolved_patches"]]
        )
    except (ValueError, KeyError, TypeError) as error:
        result.update(
            {
                "correction_status": "invalid_correction_response",
                "parse_error": str(error),
                "valid_groups": [],
                "candidate_ehr": original,
            }
        )
    return result
