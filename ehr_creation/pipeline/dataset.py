"""Reconcile construction records and write audited dataset and per-case outputs."""

import csv
import json
from collections import Counter

from .batch import manifests
from .common import load, now, save, sha, text_sha, write_rows
from .filters import diagnosis, header_audit
from .inputs import verify


def completed_dataset(root):
    target = root / "dataset"
    manifest = load(target / "dataset_manifest.json", {})
    if not manifest.get("complete"):
        return False
    for name, expected in manifest["sha256"].items():
        if sha(target / name) != expected:
            raise ValueError(f"Completed construction output changed: {name}")
    return True


def progress(root, cfg, cases, maps, attempts):
    stages = {
        str(s): dict(Counter(r["status"] for r in maps[s].values())) for s in [1, 2]
    }
    unresolved = sum(d.get("technical_failure", 0) for d in stages.values())
    expected2 = {p for p, r in maps[1].items() if r["status"] == "success"}
    complete = (
        len(maps[1]) == len(cases) and not unresolved and set(maps[2]) == expected2
    )
    parts = []
    pending = 0
    attempt_count = 0
    submitted_unique = {1: set(), 2: set()}
    registered_pending = {1: set(), 2: set()}
    for folder, m in manifests(root):
        receipt = load(folder / "submission.json")
        state = load(folder / "status.json", receipt or {})
        if not (folder / "collected.json").exists():
            registered_pending[m["stage"]].update(m["pmcids"])
        if receipt:
            attempt_count += m["count"]
            submitted_unique[m["stage"]].update(m["pmcids"])
            if not (folder / "collected.json").exists():
                pending += 1
        parts.append(
            {
                "part": folder.name,
                "stage": m["stage"],
                "kind": m["kind"],
                "requests": m["count"],
                "batch_id": receipt.get("id") if receipt else None,
                "status": state.get("status", "prepared"),
                "collected": (folder / "collected.json").exists(),
            }
        )
    final = [r for r in maps[2].values() if r["status"] == "success"]
    diagnosed = sum(bool(diagnosis(r["model_output"])) for r in final)
    schema_flagged = sum(
        not header_audit(r["model_output"], cfg["cohort"])["headers_in_expected_order"]
        for r in final
    )
    usage = Counter()
    for stage in [1, 2]:
        for history in attempts[stage].values():
            for r in history:
                u = r.get("usage") or {}
                for k in ["prompt_tokens", "completion_tokens", "total_tokens"]:
                    usage[k] += u.get(k, 0)
    attention = []
    for stage in [1, 2]:
        for pmcid, row in maps[stage].items():
            if (
                row["status"] == "technical_failure"
                and pmcid not in registered_pending[stage]
                and (
                    not row["retryable"]
                    or len(attempts[stage][pmcid])
                    >= 1 + cfg["max_recovery_attempts_per_record"]
                )
            ):
                attention.append(
                    {
                        "stage": stage,
                        "pmcid": pmcid,
                        "part": row["part"],
                        "http_status": row["http_status"],
                        "finish_reason": row["finish_reason"],
                        "retryable": row["retryable"],
                    }
                )
    complete = complete and pending == 0 and not any(registered_pending.values())
    state = (
        "completed"
        if complete
        else (
            "prepared"
            if attempt_count == 0
            else (
                "needs_attention"
                if attention and not pending and not any(registered_pending.values())
                else "running"
            )
        )
    )
    value = {
        "updated_at": now(),
        "complete": complete,
        "state": state,
        "input_count": len(cases),
        "submitted_unique": {str(s): len(v) for s, v in submitted_unique.items()},
        "stages": stages,
        "pending_batches": pending,
        "request_attempts_submitted": attempt_count,
        "constructed_ehrs": len(final),
        "with_diagnoses": diagnosed,
        "empty_or_missing_diagnoses": len(final) - diagnosed,
        "schema_audit_flagged": schema_flagged,
        "unresolved_processing_outcomes": unresolved,
        "requires_attention": attention,
        "usage": dict(usage),
        "batches": parts,
        "note": "Construction outputs precede clinical error correction. Counts measure yield, not clinical accuracy.",
    }
    save(root / "status.json", value)
    save(root / "paper/construction_statistics.json", value)
    lines = [
        "# Full-data EHR construction",
        "",
        f'Status: {value["state"]}. Updated UTC: {value["updated_at"]}.',
        "",
        "| Stage or outcome | Count |",
        "|---|---:|",
        f"| Frozen source reports | {len(cases)} |",
    ]
    for stage in [1, 2]:
        lines.append(
            f"| Stage {stage} unique inputs submitted | {len(submitted_unique[stage])} |"
        )
        for status, count in sorted(stages[str(stage)].items()):
            lines.append(f"| Stage {stage}: {status} | {count} |")
    lines += [
        f"| Constructed EHRs before correction | {len(final)} |",
        f"| With documented diagnosis section | {diagnosed} |",
        f"| Empty/missing diagnosis audit subset | {len(final)-diagnosed} |",
        f"| Schema audit flags (no automatic exclusion) | {schema_flagged} |",
        f"| Pending batches | {pending} |",
        f"| Request attempts including recovery | {attempt_count} |",
        f"| Unresolved processing outcomes | {unresolved} |",
        "",
        "The clinical prompts match the selected construction for this cohort. Stage 2 receives only its successful stage-1 draft. Technical failures are separated from clinical rejections. Empty diagnoses are audited without a new mandatory exclusion. Counts remain provisional until both stages and all identity/hash checks finish. Subsequent clinical error detection/correction is outside these construction counts.",
    ]
    (root / "paper/construction_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf8"
    )
    return value


def finalize(root, cfg, cases, maps, status):
    if not status["complete"]:
        return
    target = root / "dataset"
    target.mkdir(parents=True, exist_ok=True)
    if completed_dataset(root):
        return
    all_status = []
    final = []
    empty = []
    with_diag = []
    schema = []
    for case in cases:
        p = case["pmcid"]
        first = maps[1][p]
        second = maps[2].get(p)
        source_hash = text_sha(case["content"])
        if first["input_text_sha256"] != source_hash:
            raise ValueError(
                f"Stage 1 request does not match its frozen case report: {p}"
            )
        if second is not None:
            draft_hash = text_sha(first["model_output"])
            if (
                second["input_text_sha256"] != draft_hash
                or second["parent_draft_sha256"] != draft_hash
            ):
                raise ValueError(
                    f"Stage 2 request does not match its Stage 1 draft: {p}"
                )
        record = {
            "pmcid": p,
            "article_title": case.get("title", case.get("article_title")),
            "case_report": case["content"],
            "version_id": cfg["source_version_id"],
            "model": cfg["model"],
            "gen_step_1": first["model_output"],
            "gen_step_2": second["model_output"] if second else None,
            "stage_statuses": [
                first["status"],
                second["status"] if second else "not_sent_after_prior_exclusion",
            ],
            "pipeline_status": (
                "generated"
                if second and second["status"] == "success"
                else "model_rejection"
            ),
            "generated_ehr": (
                second["model_output"]
                if second and second["status"] == "success"
                else None
            ),
            "source_text_sha256": source_hash,
        }
        if record["generated_ehr"]:
            record["diagnosis_section_content"] = diagnosis(record["generated_ehr"])
            record["has_documented_diagnosis_section"] = bool(
                record["diagnosis_section_content"]
            )
            record["structure_audit"] = header_audit(
                record["generated_ehr"], cfg["cohort"]
            )
            final.append(record)
            (with_diag if record["has_documented_diagnosis_section"] else empty).append(
                record
            )
            if not record["structure_audit"]["headers_in_expected_order"]:
                schema.append(record)
        all_status.append(record)
    assert len(all_status) == len(cases) and len({r["pmcid"] for r in final}) == len(
        final
    )
    assert len(final) + sum(
        r["pipeline_status"] == "model_rejection" for r in all_status
    ) == len(cases)
    files = {
        "constructed_ehrs.jsonl": final,
        "all_input_statuses.jsonl": all_status,
        "model_rejections.jsonl": [
            r for r in all_status if r["pipeline_status"] == "model_rejection"
        ],
        "with_diagnoses.jsonl": with_diag,
        "empty_or_missing_diagnoses.jsonl": empty,
        "schema_audit_flagged.jsonl": schema,
    }
    for name, records in files.items():
        write_rows(target / name, records)
    write_rows(root / "results/final_outputs.jsonl", final)
    save(target / "construction_statistics.json", status)
    with (target / "construction_statistics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "measure", "count"])
        writer.writerow(["input", "source_reports", len(cases)])
        for stage, counts in status["stages"].items():
            for measure, n in counts.items():
                writer.writerow([stage, measure, n])
        for k in [
            "constructed_ehrs",
            "with_diagnoses",
            "empty_or_missing_diagnoses",
            "schema_audit_flagged",
            "unresolved_processing_outcomes",
            "request_attempts_submitted",
        ]:
            writer.writerow(["overall", k, status[k]])
    (target / "construction_report.md").write_bytes(
        (root / "paper/construction_report.md").read_bytes()
    )
    for folder, meta in manifests(root):
        assert sha(folder / "requests.jsonl") == meta["requests_sha256"]
        assert sha(folder / "request_index.jsonl") == meta["index_sha256"]
        collected = load(folder / "collected.json")
        if collected:
            assert sha(folder / "parsed.jsonl") == collected["parsed_sha256"]
            for name, digest in collected["raw_hashes"].items():
                assert sha(folder / name) == digest
    verify(root)
    audit = {
        "complete": True,
        "checks_passed": True,
        "checked_at": now(),
        "checks": [
            "frozen cohort and prompt hashes unchanged",
            "every source PMCID accounted for",
            "stage-2 input equals its successful original draft",
            "no duplicate resolved requests",
            "no unresolved technical outcomes",
            "model rejections partitioned from generated outputs",
            "diagnosis and schema subsets are audit outputs",
            "original request and response hashes verified",
        ],
        "input_count": len(cases),
        "constructed_ehrs": len(final),
        "clinical_validation": "Not yet performed on this full cohort; source-grounded error correction is a subsequent workflow.",
    }
    save(target / "completion_audit.json", audit)
    hashes = {
        p.name: sha(p)
        for p in target.iterdir()
        if p.is_file() and p.name != "dataset_manifest.json"
    }
    save(
        target / "dataset_manifest.json",
        {
            "complete": True,
            "created_at": now(),
            "records": len(final),
            "source_run": str(root),
            "primary_dataset": "constructed_ehrs.jsonl",
            "input_count": len(cases),
            "input_sha256": cfg["input_sha256"],
            "prompt_hashes": load(root / "frozen_manifest.json")["prompt_text_sha256"],
            "sha256": hashes,
            "processing_stage": "EHR construction complete; before clinical error detection/correction.",
        },
    )
    save(root / "completion_audit.json", audit)
    print(
        json.dumps(
            {
                "event": "construction_complete",
                "constructed_ehrs": len(final),
                "data_folder": str(target),
            }
        ),
        flush=True,
    )
