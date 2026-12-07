"""Reconcile audit outcomes and export the curated and excluded cohorts."""

from collections import Counter, defaultdict

from .batch import manifests
from .common import load, now, rows, save, sha, text_sha as tsha, write_rows as write
from .patches import apply_patches


def completed_dataset(root):
    target = root / "dataset"
    manifest = load(target / "dataset_manifest.json", {})
    if not manifest.get("complete"):
        return False
    for name, expected in manifest["sha256"].items():
        if sha(target / name) != expected:
            raise ValueError(f"Completed error pipeline output changed: {name}")
    return True


def progress(root, cfg, analysis):
    items = manifests(root)
    usage = defaultdict(Counter)
    batches = []
    for folder, m in items:
        s = (
            load(folder / "status.json")
            or load(folder / "submission.json")
            or {"status": "prepared"}
        )
        batches.append(
            {
                "part": folder.name,
                "model": m["model"],
                "stage": m["stage"],
                "kind": m["kind"],
                "requests": m["count"],
                "status": s.get("status", "submitted" if s.get("id") else "prepared"),
                "batch_id": s.get("id"),
                "collected": (folder / "collected.json").exists(),
            }
        )
        for r in rows(folder / "parsed.jsonl"):
            u = r.get("usage") or {}
            co = m["cohort"]
            usage[co]["prompt_tokens"] += u.get("prompt_tokens", 0)
            usage[co]["completion_tokens"] += u.get("completion_tokens", 0)
            usage[co]["cached_tokens"] += (u.get("prompt_tokens_details") or {}).get(
                "cached_tokens", 0
            )
    active = sum(bool(b["batch_id"]) and not b["collected"] for b in batches)
    unsubmitted = sum(not b["batch_id"] for b in batches)
    completed = sum(f["pipeline_status"] == "complete" for f in analysis["final"])
    done = completed == cfg["input_count"] and not active and not unsubmitted
    needs = (
        bool(analysis["unresolved"])
        and not active
        and not unsubmitted
        and not any(analysis["new"].values())
        and not any(analysis["retry"].values())
    )
    status = {
        "updated_at": now(),
        "state": "completed" if done else "requires_attention" if needs else "running",
        "complete": done,
        "input_count": cfg["input_count"],
        "pipeline_complete_cases": completed,
        "unresolved_cases": len(analysis["unresolved"]),
        "active_batches": active,
        "unsubmitted_batches": unsubmitted,
        "submitted_request_attempts": sum(
            b["requests"] for b in batches if b["batch_id"]
        ),
        "cohorts": {
            co: {
                "input_count": c["count"],
                "model": c["model"],
                "audits": c["audits"],
                "threshold": c["threshold"],
                "routing_counts": dict(analysis["categories"][co]),
                "complete_cases": sum(
                    f["pipeline_status"] == "complete" and f["cohort"] == co
                    for f in analysis["final"]
                ),
            }
            for co, c in cfg["cohorts"].items()
        },
        "usage": {co: dict(u) for co, u in usage.items()},
        "batches": batches,
        "clinical_accuracy_evaluated": False,
    }
    save(root / "status.json", status)
    write(root / "results/unresolved_tasks.jsonl", analysis["unresolved"])
    return status


def package(root, cfg, analysis, status):
    dest = root / "dataset"
    dest.mkdir(parents=True, exist_ok=True)
    final = analysis["final"]
    curated = [
        f for f in final if f["pipeline_status"] == "complete" and not f["discarded"]
    ]
    write(dest / "all_case_results.jsonl", final)
    write(dest / "curated_ehrs.jsonl", curated)
    write(
        dest / "excluded_more_than_two_sections.jsonl",
        [f for f in final if f["discarded"]],
    )
    write(
        dest / "failures_or_unparsed.jsonl",
        [f for f in final if f["pipeline_status"] != "complete"],
    )
    write(
        dest / "group_audit_flags.jsonl",
        [
            {
                "pmcid": f["pmcid"],
                "cohort": f["cohort"],
                "invalid_proposed_groups": f["invalid_groups"],
                "verification_invalid_groups": f["verification_invalid_groups"],
            }
            for f in final
            if f["invalid_groups"] or f["verification_invalid_groups"]
        ],
    )
    write(
        dest / "cohort_assignments.jsonl", rows(root / "data/cohort_assignments.jsonl")
    )
    recovery = analysis["format_recovery"]
    if any(recovery.values()):
        save(dest / "format_recovery.json", recovery)
    save(
        dest / "statistics.json",
        status
        | {
            "curated_records_provisional": len(curated),
            "excluded_more_than_two": sum(f["discarded"] for f in final),
            "changed_cases": sum(
                f["generated_ehr_after_correction"] != f["generated_ehr"]
                for f in curated
            ),
            "accepted_groups": sum(len(f["accepted_groups"]) for f in final),
            "invalid_proposed_groups": sum(len(f["invalid_groups"]) for f in final),
            "verification_evidence_flags": sum(
                len(f["verification_invalid_groups"]) for f in final
            ),
        },
    )
    if status["complete"]:
        assert (
            len(final) == cfg["input_count"]
            and len({f["pmcid"] for f in final}) == cfg["input_count"]
        )
        for f in final:
            assert (
                tsha(f["case_report"]) == f["source_sha256"]
                and tsha(f["generated_ehr"]) == f["ehr_sha256"]
            )
            expected = apply_patches(
                f["generated_ehr"],
                [
                    p
                    for g in f["valid_groups"]
                    if g["group_id"] in f["accepted_groups"]
                    for p in g["resolved_patches"]
                ],
            )
            assert expected == f["generated_ehr_after_correction"]
        for folder, meta in manifests(root):
            collected = load(folder / "collected.json")
            if not collected:
                raise ValueError(f"Missing collection record for {folder.name}")
            hashes = {
                "requests.jsonl": meta["requests_sha256"],
                "request_index.jsonl": meta["index_sha256"],
                "parsed.jsonl": collected["parsed_sha256"],
                **collected["raw_hashes"],
            }
            for name, expected in hashes.items():
                if sha(folder / name) != expected:
                    raise ValueError(
                        f"Archived request or response changed: {folder.name}/{name}"
                    )
        exceptions = recovery["consensus_exceptions"]
        save(
            dest / "completion_audit.json",
            {
                "complete": True,
                "checked_at": now(),
                "source_identity_hashes_verified": True,
                "accepted_group_reapplication_verified": True,
                "all_expected_audits_valid": not exceptions,
                "unresolved_cases": 0,
                "scheduled_audits_per_case": 5,
                "accepted_flag_alias_slots": len(recovery["accepted"]),
                "incomplete_audit_cases": len(exceptions),
                "effective_denominator_exceptions": sorted(exceptions),
                "checks_passed": True,
                "clinical_accuracy_not_established": True,
            },
        )
    names = [
        p.name
        for p in dest.iterdir()
        if p.is_file() and p.name != "dataset_manifest.json"
    ]
    save(
        dest / "dataset_manifest.json",
        {
            "complete": status["complete"],
            "updated_at": now(),
            "run": str(root),
            "source_input_sha256": cfg["input_sha256"],
            "all_records": len(final),
            "curated_records": len(curated),
            "primary_data": "curated_ehrs.jsonl",
            "sha256": {n: sha(dest / n) for n in names},
            "note": "Provisional until complete=true. Independent model verification does not constitute human clinical validation.",
        },
    )
