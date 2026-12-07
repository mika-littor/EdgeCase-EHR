"""Route detector outcomes to correction and verification and retry unresolved requests."""

import json
from collections import Counter, defaultdict

from .batch import collect, histories, manifests, prepare, prepare_initial, submit
from .common import emit, rows, save, text_sha as tsha
from .correction import validate_correction
from .dataset import package, progress
from .detection import detection, parse_audit, report_for
from .format_recovery import EXTENDED_ATTEMPTS, exhausted_consensus, recover_alias
from .requests import taskkey, user_text
from .verification import finalize_record, verification_text


def analyze(root, cfg, cases):
    history, registered, pending = histories(root)
    outcomes = {}
    attempt_status = {}
    alias_parses = {}
    recovery = {"accepted": {}, "reviewed": {}, "consensus_exceptions": {}}
    case_by_id = {record["pmcid"]: record for record in cases}
    for k, hh in history.items():
        # API-complete but unparsable detection/JSON responses may have targeted recovery.
        valid = []
        for r in hh:
            ok = r["request_status"] == "success"
            if ok and r["stage"] == "detection":
                ok = parse_audit(r["text"])["parse_status"] == "valid"
            if ok:
                valid.append(r)
        outcomes[k] = valid[-1] if valid else hh[-1]
        index = registered[k]
        if (
            cfg["format_recovery"]
            and not valid
            and k not in pending
            and index["stage"] == "detection"
            and len(hh) >= 1 + cfg["max_recovery_attempts"]
        ):
            repaired = recover_alias(
                k,
                hh,
                case_by_id[index["pmcid"]],
                cfg["cohorts"][index["cohort"]]["expected_response_model"],
                recovery["reviewed"],
            )
            if repaired is not None:
                outcomes[k], alias_parses[k], recovery["accepted"][k] = repaired
    new = defaultdict(list)
    final = []
    unresolved = []
    categories = defaultdict(Counter)
    for source in cases:
        c = cfg["cohorts"][source["cohort"]]
        co = source["cohort"]
        p = source["pmcid"]
        r = detection(source, c, outcomes, alias_parses)
        if cfg["format_recovery"]:
            exception = exhausted_consensus(r, history, pending)
            if exception is not None:
                recovery["consensus_exceptions"][p] = exception
        for a in r["audits"]:
            k = taskkey("detection", co, p, a["audit_run"])
            if a["parse_status"] != "valid" and not r.get(
                "detection_fallback_accepted"
            ):
                attempt_status[k] = "invalid_detection"
        categories[co][r["consensus_category"]] += 1
        ck = taskkey("correction", co, p)
        correction = outcomes.get(ck) if r["correction_eligible"] else None
        if r["correction_eligible"] and ck not in registered:
            text = user_text(r, consensus_error_report=report_for(r))
            new[(co, "correction", 0)].append(
                {
                    "pmcid": p,
                    "text": text,
                    "parent_sha256": tsha(json.dumps(report_for(r), sort_keys=True)),
                }
            )
        prepared = validate_correction(r, correction)
        if r["correction_eligible"] and (
            correction is None or prepared["correction_status"] not in {"valid"}
        ):
            attempt_status[ck] = "invalid_correction"
        vk = taskkey("verification", co, p)
        if prepared["valid_groups"] and vk not in registered:
            text = verification_text(r, prepared)
            new[(co, "verification", 0)].append(
                {
                    "pmcid": p,
                    "text": text,
                    "parent_sha256": tsha(prepared["candidate_ehr"]),
                }
            )
        verification = outcomes.get(vk) if prepared["valid_groups"] else None
        f = finalize_record(r, prepared, verification)
        if prepared["valid_groups"] and (
            verification is None or f["verification_status"] != "valid"
        ):
            attempt_status[vk] = "invalid_verification"
        required = [taskkey("detection", co, p, a) for a in range(1, c["audits"] + 1)]
        if r["correction_eligible"]:
            required.append(ck)
        if prepared["valid_groups"]:
            required.append(vk)
        missing = [k for k in required if k in attempt_status or k not in outcomes]
        complete = not missing
        f["pipeline_status"] = "complete" if complete else "pending_or_unresolved"
        f["quality_annotation_status"] = (
            "not clinically evaluated; model proposals and verdicts are not reference labels"
        )
        final.append(f)
        if missing:
            unresolved.append({"pmcid": p, "cohort": co, "tasks": missing})
    # Retry only unresolved/invalid requests, preserving the exact original payload.
    retry = defaultdict(list)
    request_cache = {}
    for k in attempt_status:
        if k not in registered or k in pending:
            continue
        hh = history.get(k, [])
        if not hh:
            continue
        last = hh[-1]
        limit = 1 + cfg["max_recovery_attempts"]
        if (
            cfg["format_recovery"]
            and last["stage"] == "detection"
            and last["request_status"] == "success"
        ):
            limit = EXTENDED_ATTEMPTS
        if len(hh) >= limit:
            continue
        if last["request_status"] != "success" and not last.get("retryable"):
            continue
        idx = registered[k]
        folder = root / "batches" / idx["part"]
        if idx["part"] not in request_cache:
            request_cache[idx["part"]] = {
                x["custom_id"]: x for x in rows(folder / "requests.jsonl")
            }
        req = request_cache[idx["part"]][k]
        if tsha(req["body"]["messages"][1]["content"]) != idx["input_text_sha256"]:
            raise ValueError(f"Saved recovery input does not match its hash: {k}")
        retry[(idx["cohort"], idx["stage"], idx["audit"])].append(
            {
                "pmcid": idx["pmcid"],
                "text": req["body"]["messages"][1]["content"],
                "parent_sha256": idx.get("parent_sha256"),
                "retry_of": idx["part"],
            }
        )
    return {
        "final": final,
        "unresolved": unresolved,
        "new": new,
        "retry": retry,
        "categories": categories,
        "format_recovery": recovery,
    }


def advance(root, cfg, cases, key):
    prepare_initial(root, cfg, cases)
    for folder, m in manifests(root):
        collect(folder, m, key, cfg)
    analysis = analyze(root, cfg, cases)
    for (co, stage, audit), items in analysis["new"].items():
        prepare(root, cfg, co, stage, items, audit)
    for (co, stage, audit), items in analysis["retry"].items():
        prepare(root, cfg, co, stage, items, audit, "recovery")
    deferred_models = set()
    for folder, m in manifests(root):
        if (folder / "submission.json").exists() or m["model"] in deferred_models:
            continue
        if not submit(root, folder, m, key, cfg):
            deferred_models.add(m["model"])
    # New registrations become pending; recompute before publishing counts.
    analysis = analyze(root, cfg, cases)
    status = progress(root, cfg, analysis)
    if any(analysis["format_recovery"].values()):
        save(root / "format_recovery.json", analysis["format_recovery"])
    package(root, cfg, analysis, status)
    save(root / "paper/provisional_counts.json", status)
    emit(
        "progress",
        state=status["state"],
        submitted_requests=status["submitted_request_attempts"],
        active_batches=status["active_batches"],
        complete_cases=status["pipeline_complete_cases"],
    )
    return status
