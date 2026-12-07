"""Build verifier inputs and apply only verified, evidence-checked groups."""

import json

from .detection import report_for
from .patches import apply_patches, quote_present
from .schemas import VERIFICATION_SCHEMA, contract


def verification_text(record, prepared):
    data = {
        "case_report": record["case_report"],
        "original_EHR": record["generated_ehr"],
        "candidate_EHR": prepared["candidate_ehr"],
        "consensus_error_report": report_for(record),
        "proposed_corrections": {
            "finding_decisions": prepared["correction_payload"]["finding_decisions"],
            "correction_groups": [
                {k: v for k, v in g.items() if k != "resolved_patches"}
                for g in prepared["valid_groups"]
            ],
        },
    }
    return "\n\n".join(
        f"<{k}>\n{v if isinstance(v,str) else json.dumps(v,ensure_ascii=False)}\n</{k}>"
        for k, v in data.items()
    )


def finalize_record(record, prepared, response):
    original = record["generated_ehr"]
    groups = prepared["valid_groups"]
    final = (
        record
        | prepared
        | {
            "generated_ehr_after_correction": original,
            "verification_response": response,
            "verification_status": "not_required",
            "group_decisions": [],
            "accepted_groups": [],
            "verification_invalid_groups": [],
            "fixed_section_count": 0,
            "annotation_status": "pending annotation review",
        }
    )
    if not groups:
        return final
    if response is None or response["request_status"] != "success":
        final["verification_status"] = (response or {}).get(
            "request_status", "missing_response"
        )
        return final
    try:
        payload = json.loads(response["text"])
        contract(payload, VERIFICATION_SCHEMA)
        decisions = payload["group_decisions"]
        expected = {g["group_id"] for g in groups}
        if (
            len(decisions) != len(expected)
            or {d["group_id"] for d in decisions} != expected
        ):
            raise ValueError("Missing, duplicate, or unexpected verification decisions")
        accepted = set()
        for decision in decisions:
            if decision["verdict"] == "ACCEPT":
                try:
                    if decision["unresolved_within_group"]:
                        raise ValueError("Unresolved group marked ACCEPT")
                    if not decision["source_quotes"] or any(
                        not quote_present(q, record["case_report"])
                        for q in decision["source_quotes"]
                    ):
                        raise ValueError("ACCEPT without exact source evidence")
                    if not quote_present(decision["original_ehr_quote"], original):
                        raise ValueError("Inexact original EHR evidence")
                    cq = decision["candidate_ehr_quote"]
                    if cq != "NONE" and not quote_present(
                        cq, prepared["candidate_ehr"]
                    ):
                        raise ValueError("Inexact candidate EHR evidence")
                    if cq == "NONE" and any(
                        p["text"]
                        for g in groups
                        if g["group_id"] == decision["group_id"]
                        for p in g["resolved_patches"]
                    ):
                        raise ValueError(
                            "Candidate quote required for additions, replacements, and relocations"
                        )
                    accepted.add(decision["group_id"])
                except ValueError as error:
                    final["verification_invalid_groups"].append(
                        {"group_id": decision["group_id"], "reason": str(error)}
                    )
        patches = [
            p
            for g in groups
            if g["group_id"] in accepted
            for p in g["resolved_patches"]
        ]
        final.update(
            {
                "verification_status": "valid",
                "group_decisions": decisions,
                "accepted_groups": sorted(accepted),
                "generated_ehr_after_correction": apply_patches(original, patches),
                "fixed_section_count": len({p["section"] for p in patches}),
            }
        )
    except (ValueError, KeyError, TypeError) as error:
        final.update(
            {
                "verification_status": "invalid_verification_response",
                "verification_parse_error": str(error),
            }
        )
    return final
