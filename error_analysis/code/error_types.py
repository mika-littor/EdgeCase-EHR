"""LLM error typing of diagnosis and ICD-10-CM errors for two forecast sets on the same notes.

  prepare  sample notes and write requests.jsonl and meta.jsonl (offline)
  send     send the requests to the OpenAI Responses API, one at a time, up to a cost limit (paid)
  report   aggregate the error types per 100 notes and as shares, with paired bootstrap intervals

The model sees the admission note, the full discharge summary, both lists and the judge's matches.
For diagnoses it types every missed reference item (available at admission or not; main problem,
complication or comorbidity; near miss) and every unmatched prediction (near miss, true but
unlisted, symptom, not confirmed, contradicted, duplicate). For ICD it types every false-positive
category. At most --cap errors per list are sent; the report reweights them to the full count."""

import argparse
import collections
import concurrent.futures
import json
import os
import random
import threading
import time
from pathlib import Path

import numpy as np

import loaders as L

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
DX = (PROMPTS / "typing_diagnosis.txt").read_text(encoding="utf-8").rstrip("\n")
ICD = (PROMPTS / "typing_icd.txt").read_text(encoding="utf-8").rstrip("\n")


def obj(props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def enum(*values):
    return {"type": "string", "enum": list(values)}


NULLINT = {"type": ["integer", "null"]}
STR = {"type": "string"}
MISS_AVAILABILITY = ("named_at_admission", "inferable_at_admission", "needs_later_information")
MISS_ROLE = ("main_problem", "complication_or_new_event", "comorbidity_or_history", "other")
DX_EXTRA = ("near_miss", "true_but_unlisted", "symptom_or_finding", "not_confirmed", "contradicted", "duplicate")
ICD_EXTRA = ("same_condition_other_category", "true_but_uncoded", "symptom_code", "not_confirmed",
             "contradicted", "unrelated_or_invalid")
DX_SCHEMA = obj({
    "missed": {"type": "array", "items": obj({
        "reference_index": {"type": "integer"},
        "availability": enum(*MISS_AVAILABILITY),
        "role": enum(*MISS_ROLE),
        "near_miss_prediction": NULLINT,
        "near_miss_kind": enum("less_specific", "more_specific", "different_subtype_or_cause", "none"),
        "reason": STR})},
    "unmatched": {"type": "array", "items": obj({
        "predicted_index": {"type": "integer"},
        "category": enum(*DX_EXTRA),
        "related_reference": NULLINT,
        "reason": STR})}})
ICD_SCHEMA = obj({"items": {"type": "array", "items": obj({
    "category_code": STR, "code_meaning": STR, "category": enum(*ICD_EXTRA),
    "related_reference": {"type": ["string", "null"]}, "reason": STR})}})


def body(cfg, instructions, payload, name, schema):
    return {"model": cfg["model"], "reasoning": {"effort": cfg["effort"]}, "store": False,
            "max_output_tokens": cfg["max_output_tokens"], "instructions": instructions,
            "input": json.dumps(payload, ensure_ascii=False, indent=1),
            "text": {"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}}}


def prepare(argv):
    ap = argparse.ArgumentParser(prog="run.py typing prepare")
    ap.add_argument("--cohort", required=True, help="cohort file or task-labeling dataset folder")
    ap.add_argument("--first", required=True, metavar="NAME=PATH[#MODEL:EFFORT]", help="first forecast set")
    ap.add_argument("--first-judge", required=True, metavar="PATH[#MODEL:EFFORT]",
                    help="diagnosis-judge run for the first set")
    ap.add_argument("--second", required=True, metavar="NAME=PATH[#MODEL:EFFORT]", help="second forecast set")
    ap.add_argument("--second-judge", required=True, metavar="PATH[#MODEL:EFFORT]")
    ap.add_argument("--notes", type=int, default=150, help="notes sampled for diagnoses (default 150)")
    ap.add_argument("--icd-notes", type=int, default=100,
                    help="the first N sampled notes also get ICD requests (default 100)")
    ap.add_argument("--cap", type=int, default=25, help="errors sent per list; more are subsampled (default 25)")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--model", default="gpt-6.2-sol", help="typing model (default gpt-6.2-sol)")
    ap.add_argument("--effort", default="low", help="reasoning effort (default low)")
    ap.add_argument("--max-output-tokens", type=int, default=8192)
    ap.add_argument("--run-dir", required=True, type=Path)
    args = ap.parse_args(argv)

    records = {r["pmcid"]: r for r in L.cohort(args.cohort)}
    a, Fa = L.forecasts(args.first)
    b, Fb = L.forecasts(args.second)
    if a == b:
        raise SystemExit("The two forecast sets need different names.")
    names = (a, b)
    J = {a: L.judged(f"{a}={args.first_judge}")[1], b: L.judged(f"{b}={args.second_judge}")[1]}
    icd = {m: {k[1]: L.categories(r) for k, r in F.items() if k[0] == "icd_codes"} for m, F in ((a, Fa), (b, Fb))}
    cfg = dict(first=a, second=b, first_forecasts=args.first, second_forecasts=args.second,
               first_judge=args.first_judge, second_judge=args.second_judge, cohort=args.cohort,
               notes=args.notes, icd_notes=args.icd_notes, cap=args.cap, seed=args.seed,
               model=args.model, effort=args.effort, max_output_tokens=args.max_output_tokens)

    def scored(m, p):
        return J[m].get(p, {}).get("status") == "scored"

    eligible = sorted(p for p in records if scored(a, p) and scored(b, p)
                      and sum(len(x) for m in names for x in L.errors(J[m][p])) > 0)
    rng = random.Random(args.seed)
    sample = rng.sample(eligible, min(args.notes, len(eligible)))
    requests, meta = [], []
    for k, p in enumerate(sample):
        record = records[p]
        note = L.admission(record)
        for m in names:
            r = J[m][p]
            missed, extra = L.errors(r)
            if not missed and not extra:
                continue
            send_missed = rng.sample(missed, min(args.cap, len(missed)))
            send_extra = rng.sample(extra, min(args.cap, len(extra)))
            payload = {"admission_note": note, "discharge_summary": record["ehr"],
                       "reference_diagnoses": dict(enumerate(r["reference_items"])),
                       "predicted_diagnoses": dict(enumerate(r["predicted_items"])),
                       "matches": [[x[0], x[1]] for x in r["matches"]],
                       "missed_reference": sorted(send_missed), "unmatched_predicted": sorted(send_extra)}
            cid = f"dx__{m}__{p}"
            requests.append({"custom_id": cid, "method": "POST", "url": "/v1/responses",
                             "body": body(cfg, DX, payload, "dx_errors", DX_SCHEMA)})
            meta.append(dict(custom_id=cid, task="dx", model=m, pmcid=p, n_missed=len(missed), n_fp=len(extra),
                             sent_missed=sorted(send_missed), sent_fp=sorted(send_extra),
                             n_ref=len(r["reference_items"]), n_pred=len(r["predicted_items"]), tp=r["tp"]))
        if k >= args.icd_notes:
            continue
        labels = record["labels"]
        ref = list(dict.fromkeys(labels["icd_10_cm_categories"]))
        for m in names:
            pred = icd[m].get(p)
            if pred is None:
                meta.append(dict(custom_id=None, task="icd", model=m, pmcid=p, unusable=True))
                continue
            wrong = [x for x in dict.fromkeys(pred) if x not in set(ref)]
            if not wrong:
                meta.append(dict(custom_id=None, task="icd", model=m, pmcid=p, n_fp=0, n_pred=len(set(pred))))
                continue
            sent = rng.sample(wrong, min(args.cap, len(wrong)))
            payload = {"admission_note": note, "discharge_summary": record["ehr"],
                       "reference_discharge_diagnoses": labels["textual_discharge_diagnoses"],
                       "reference_icd10cm_codes": labels.get("icd_10_cm_codes", []),
                       "reference_categories": ref, "predicted_categories": list(dict.fromkeys(pred)),
                       "false_positive_categories": sent}
            cid = f"icd__{m}__{p}"
            requests.append({"custom_id": cid, "method": "POST", "url": "/v1/responses",
                             "body": body(cfg, ICD, payload, "icd_errors", ICD_SCHEMA)})
            meta.append(dict(custom_id=cid, task="icd", model=m, pmcid=p, n_fp=len(wrong), sent=sent,
                             n_pred=len(set(pred)), n_ref=len(ref)))
    args.run_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("requests.jsonl", requests), ("meta.jsonl", meta)):
        with (args.run_dir / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=name == "meta.jsonl") + "\n")
    (args.run_dir / "config.json").write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    sizes = [len(json.dumps(r)) for r in requests]
    print(f"eligible notes {len(eligible)}, sampled {len(sample)}; requests {len(requests)} "
          f"(diagnosis {sum(m['task'] == 'dx' and bool(m['custom_id']) for m in meta)}, "
          f"ICD {sum(m['task'] == 'icd' and bool(m['custom_id']) for m in meta)})")
    print(f"errors sent: missed {sum(len(m['sent_missed']) for m in meta if m['task'] == 'dx')}, "
          f"unmatched {sum(len(m['sent_fp']) for m in meta if m['task'] == 'dx')}, "
          f"ICD {sum(len(m.get('sent', [])) for m in meta if m['task'] == 'icd')}")
    print(f"about {sum(sizes) / 3.6 / 1e6:.2f}M input tokens in all (characters / 3.6)")


def message_text(response):
    return [o for o in response["output"] if o.get("type") == "message"][0]["content"][0]["text"]


def cost(usage, price_in, price_out):
    usage = usage or {}
    return usage.get("input_tokens", 0) / 1e6 * price_in + usage.get("output_tokens", 0) / 1e6 * price_out


def send(argv):
    ap = argparse.ArgumentParser(prog="run.py typing send", description=(
        "Send prepared requests one at a time with OPENAI_API_KEY. Answers are saved under responses/ and "
        "skipped on a rerun. Sending stops once the estimated cost of all saved answers passes --max-usd."))
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--max-usd", required=True, type=float, help="stop after this estimated total cost")
    ap.add_argument("--price-in", type=float, default=2.0, help="USD per million input tokens (default 2.00)")
    ap.add_argument("--price-out", type=float, default=10.0, help="USD per million output tokens (default 10.00)")
    ap.add_argument("--limit", type=int, help="send only the first N requests, for a pilot")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    from openai import OpenAI

    folder = args.run_dir / "responses"
    folder.mkdir(exist_ok=True)
    with (args.run_dir / "requests.jsonl").open(encoding="utf-8") as handle:
        todo = [json.loads(line) for line in handle]
    if args.limit:
        todo = todo[:args.limit]
    client = OpenAI(max_retries=2, timeout=600)
    lock = threading.Lock()
    spent = [sum(cost(json.loads(f.read_text()).get("usage"), args.price_in, args.price_out)
                 for f in folder.glob("*.json"))]
    stop = [spent[0] > args.max_usd]

    def run(request):
        path = folder / f"{request['custom_id']}.json"
        if path.exists() or stop[0]:
            return "skipped"
        error = ""
        for attempt in range(3):
            try:
                response = client.responses.create(**request["body"]).model_dump()
                json.loads(message_text(response))
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(response), encoding="utf-8")
                os.replace(tmp, path)
                with lock:
                    spent[0] += cost(response.get("usage"), args.price_in, args.price_out)
                    stop[0] = stop[0] or spent[0] > args.max_usd
                return "saved"
            except Exception as exc:  # retried, then reported
                error = f"{type(exc).__name__}: {str(exc)[:200]}"
                time.sleep(10 * (attempt + 1))
        return "failed " + error

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, todo))
    print(dict(collections.Counter(r.split()[0] for r in results)))
    for request, result in zip(todo, results):
        if result.startswith("failed"):
            print(request["custom_id"], result)
    print(f"estimated cost of saved answers ${spent[0]:.2f} (limit {args.max_usd}); stopped early: {stop[0]}")


def report(argv):
    ap = argparse.ArgumentParser(prog="run.py typing report")
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args(argv)
    run = args.run_dir
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    A, B = cfg["first"], cfg["second"]
    with (run / "meta.jsonl").open(encoding="utf-8") as handle:
        meta = [json.loads(line) for line in handle]
    with (run / "requests.jsonl").open(encoding="utf-8") as handle:
        requests = {r["custom_id"]: r for r in map(json.loads, handle)}

    def answer(cid):
        path = run / "responses" / f"{cid}.json"
        return json.loads(message_text(json.loads(path.read_text()))) if path.exists() else None

    dx_notes = sorted({m["pmcid"] for m in meta if m["task"] == "dx"})
    icd_all = sorted({m["pmcid"] for m in meta if m["task"] == "icd"})
    runaway = {m["pmcid"]: (m["model"], m["n_fp"]) for m in meta if m["task"] == "icd" and m.get("n_fp", 0) > cfg["cap"]}
    unusable = {(m["model"], m["pmcid"]) for m in meta if m["task"] == "icd" and m.get("unusable")}
    icd_notes = [p for p in icd_all if p not in runaway]
    C = {t: {m: collections.defaultdict(collections.Counter) for m in (A, B)} for t in ("miss", "fp", "icd")}
    problems = collections.Counter()
    missing = []
    examples = collections.defaultdict(list)
    for m in meta:
        cid = m["custom_id"]
        if m["task"] == "dx":
            out = answer(cid)
            if out is None:
                missing.append(cid)
                continue
            payload = json.loads(requests[cid]["body"]["input"])
            w_missed = m["n_missed"] / max(1, len(m["sent_missed"]))
            w_extra = m["n_fp"] / max(1, len(m["sent_fp"]))
            if sorted(x["reference_index"] for x in out["missed"]) != m["sent_missed"]:
                problems["diagnosis: missed indices differ from those sent"] += 1
            seen = set()
            for x in out["missed"]:
                i = x["reference_index"]
                if i not in m["sent_missed"] or i in seen:
                    continue
                seen.add(i)
                c = C["miss"][m["model"]][m["pmcid"]]
                c["all"] += w_missed
                c["avail:" + x["availability"]] += w_missed
                c["role:" + x["role"]] += w_missed
                near = x["near_miss_prediction"] is not None
                c["near_miss" if near else "no_near_miss"] += w_missed
                if near:
                    c["nm:" + x["near_miss_kind"]] += w_missed
                c[f"ar:{x['availability']}|{x['role']}"] += w_missed
                if x["availability"] != "needs_later_information":
                    c["avail:admission"] += w_missed
                key = "miss:" + x["availability"]
                if len(examples[key]) < 4:
                    examples[key].append((m["model"], payload["reference_diagnoses"][str(i)], x["reason"]))
            if sorted(x["predicted_index"] for x in out["unmatched"]) != m["sent_fp"]:
                problems["diagnosis: unmatched indices differ from those sent"] += 1
            seen = set()
            for x in out["unmatched"]:
                i = x["predicted_index"]
                if i not in m["sent_fp"] or i in seen:
                    continue
                seen.add(i)
                c = C["fp"][m["model"]][m["pmcid"]]
                c["all"] += w_extra
                c[x["category"]] += w_extra
                key = "fp:" + x["category"]
                if len(examples[key]) < 4:
                    examples[key].append((m["model"], payload["predicted_diagnoses"][str(i)], x["reason"]))
        elif m["task"] == "icd" and cid:
            out = answer(cid)
            if out is None:
                missing.append(cid)
                continue
            w = m["n_fp"] / len(m["sent"])
            if sorted(x["category_code"] for x in out["items"]) != sorted(m["sent"]):
                problems["ICD: codes differ from those sent"] += 1
            seen = set()
            for x in out["items"]:
                k = x["category_code"]
                if k not in m["sent"] or k in seen:
                    continue
                seen.add(k)
                c = C["icd"][m["model"]][m["pmcid"]]
                c["all"] += w
                c[x["category"]] += w
                key = "icd:" + x["category"]
                if len(examples[key]) < 4:
                    examples[key].append((m["model"], k + " " + x["code_meaning"], x["reason"]))
    print("missing responses", len(missing), "problems", dict(problems))

    TP, NREF = {}, {}
    for name, spec in ((A, cfg["first_judge"]), (B, cfg["second_judge"])):
        J = L.judged(f"{name}={spec}")[1]
        TP[name] = {p: J[p]["tp"] for p in dx_notes}
        NREF[name] = {p: J[p]["reference_count"] for p in dx_notes}
    rng = np.random.default_rng(args.seed)

    def boot(task, notes, keys):
        n = len(notes)
        idx = rng.integers(0, n, (args.draws, n))
        rows = []
        for k in keys:
            a = np.array([C[task][A][p][k] for p in notes])
            b = np.array([C[task][B][p][k] for p in notes])
            ta = np.array([C[task][A][p]["all"] for p in notes])
            tb = np.array([C[task][B][p]["all"] for p in notes])
            d = (a[idx].sum(1) - b[idx].sum(1)) / n * 100
            lo, hi = np.percentile(d, [2.5, 97.5])
            sa = a[idx].sum(1) / np.maximum(ta[idx].sum(1), 1e-9)
            sb = b[idx].sum(1) / np.maximum(tb[idx].sum(1), 1e-9)
            slo, shi = np.percentile((sa - sb) * 100, [2.5, 97.5])
            rows.append([k, f"{a.sum() / n * 100:.0f}", f"{b.sum() / n * 100:.0f}",
                         f"{(a.sum() - b.sum()) / n * 100:+.0f} [{lo:+.0f}, {hi:+.0f}]",
                         f"{100 * a.sum() / ta.sum():.0f}", f"{100 * b.sum() / tb.sum():.0f}",
                         f"{100 * (a.sum() / ta.sum() - b.sum() / tb.sum()):+.0f} [{slo:+.0f}, {shi:+.0f}]"])
        return rows

    md = L.Report()
    head = ["Type", f"{A} per 100 notes", f"{B} per 100 notes", f"{A} − {B} per 100 notes [95% CI]",
            f"{A} share %", f"{B} share %", f"{A} − {B} share, points [95% CI]"]
    md.add(f"### Dx: missed reference diagnoses ({len(dx_notes)} paired notes)\n")
    md.table(head, boot("miss", dx_notes, [
        "all", "avail:named_at_admission", "avail:inferable_at_admission", "avail:admission",
        "avail:needs_later_information", "role:main_problem", "role:complication_or_new_event",
        "role:comorbidity_or_history", "role:other", "near_miss", "nm:less_specific", "nm:more_specific",
        "nm:different_subtype_or_cause"]))
    md.add("### Dx: unmatched predictions (false positives)\n")
    md.table(head, boot("fp", dx_notes, ["all", *DX_EXTRA]))
    md.add(f"### ICD: false-positive categories ({len(icd_notes)} paired notes; {len(runaway)} note(s) with a runaway "
           f"list of >{cfg['cap']} false-positive codes set aside: {runaway}; unusable lists in the sample: "
           f"{A} {sum(1 for x in unusable if x[0] == A)}, {B} {sum(1 for x in unusable if x[0] == B)})\n")
    md.table(head, boot("icd", icd_notes, ["all", *ICD_EXTRA]))
    md.add("### Dx misses: availability × role (share of each model's misses, %)\n")
    roles = [("main_problem", "main"), ("complication_or_new_event", "complication"),
             ("comorbidity_or_history", "comorbidity"), ("other", "other")]
    rows = []
    for availability in MISS_AVAILABILITY:
        row = [availability]
        for name in (A, B):
            total = sum(C["miss"][name][p]["all"] for p in dx_notes)
            for role, _ in roles:
                row.append(f"{100 * sum(C['miss'][name][p][f'ar:{availability}|{role}'] for p in dx_notes) / total:.0f}")
        rows.append(row)
    md.table(["Availability"] + [f"{name} {short}" for name in (A, B) for _, short in roles], rows)
    md.add("### Dx misses as a share of all reference diagnoses in the sample\n")
    rows = []
    for name in (A, B):
        tp = sum(TP[name][p] for p in dx_notes)
        nref = sum(NREF[name][p] for p in dx_notes)

        def g(k):
            return sum(C["miss"][name][p][k] for p in dx_notes)

        rows.append([name, nref, f"{100 * tp / nref:.1f}", f"{100 * (tp + g('near_miss')) / nref:.1f}",
                     f"{100 * g('near_miss') / nref:.1f}",
                     f"{100 * (g('avail:named_at_admission') + g('avail:inferable_at_admission')) / nref:.1f}",
                     f"{100 * g('avail:needs_later_information') / nref:.1f}"])
    md.table(["Model", f"Reference items (all {len(dx_notes)} notes)", "Matched (recall)",
              "Recall counting near misses", "Missed, with a near-miss prediction",
              "Missed, named or inferable at admission", "Missed, established during the stay"], rows)
    md.add("### Examples (model, item, reason)\n")
    for k in sorted(examples):
        md.add(f"**{k}**")
        for name, item, reason in examples[k][:3]:
            md.add(f'- {name}: "{item[:110]}" — {reason}')
        md.add("")
    (run / "report.md").write_text(md.text(), encoding="utf-8")
    print(md.text())


def main(argv=None):
    import sys

    argv = sys.argv[1:] if argv is None else argv
    commands = {"prepare": prepare, "send": send, "report": report}
    if not argv or argv[0] not in commands:
        print(__doc__)
        raise SystemExit(2 if argv and argv[0] not in ("-h", "--help") else 0)
    commands[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
