"""Exercise reviewer entry points offline with one invented article and note."""

import csv
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from run_ehr import verify as verify_ehr
from conclusion_labeling import run as extraction
from judges.pipeline.scoring import maximum_matching
from zero_shot.pipeline import cloud
from zero_shot.pipeline.common import load, rows, save, sha, write_rows

ROOT = Path(__file__).resolve().parent
CASE = "PMC900000001"
DIAGNOSIS = "Illustrative diagnosis"
QUOTE = "This invented case illustrates the value of documenting uncertainty."
XML = f"""<article article-type="case-report">
<front><article-meta><article-id pub-id-type="pmcid">{CASE}</article-id>
<title-group><article-title>Invented example</article-title></title-group>
<abstract><p>This report was invented for the smoke test.</p></abstract></article-meta></front>
<body><sec><title>Case presentation</title><p>An invented encounter is described.</p></sec>
<sec><title>Discussion</title><p>{QUOTE}</p></sec></body></article>"""
EHR = f"""Chief Complaint:
Illustrative presentation.

History of Present Illness:
The encounter and note are invented.

Brief Hospital Course:
An uneventful illustrative stay.

Discharge Diagnosis:
1. {DIAGNOSIS}"""


def run(stage, *args):
    command = [sys.executable, "-B", str(ROOT / stage), *map(str, args)]
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.endswith("_API_KEY")
    }
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        raise RuntimeError(
            f"{stage} {args[0]} failed\n{result.stdout}\n{result.stderr}"
        )


def verify_empty_cohort(work):
    directory = work / "empty"
    save(directory / "01_filtration/data/search_pool.json", [])
    run(
        "run_ehr.py",
        "run",
        "--run-dir",
        directory,
        "--cohort",
        "extension",
        "--start-date",
        "2026-11-23",
        "--end-date",
        "2026-11-30",
    )
    report = verify_ehr(directory)
    assert report == {
        "publication_start": "2026-11-23",
        "publication_end": "2026-11-30",
        "filtered_reports": 0,
        "constructed_ehrs": 0,
        "curated_ehrs": 0,
    }
    (directory / "03_error_pipeline/dataset/curated_ehrs.jsonl").write_bytes(b"{}\n")
    try:
        verify_ehr(directory)
    except ValueError as error:
        assert "checksum mismatch" in str(error)
    else:
        raise AssertionError("Modified EHR export passed the integrity check.")


def verify_preparation(work):
    xml = work / f"{CASE}.xml"
    xml.write_text(XML, encoding="utf-8")
    filtration = ROOT / "download_and_filtration"
    parser = runpy.run_path(str(filtration / "source_snapshot/filter_metadata.py"))
    good, article, error = parser["parse_case_report_xml"](str(xml))
    assert good and not error and article["pmcid"] == CASE
    cleaner = runpy.run_path(
        str(filtration / "source_snapshot/combine_filtered_cases.py")
    )
    cleaned = cleaner["clean_case_content"](article["content"])
    assert "An invented encounter is described." in cleaned
    assert QUOTE not in cleaned

    filtering = work / "filtration"
    entry = runpy.run_path(str(filtration / "run.py"))
    entry["initialize"](filtering, "parent", None)
    input_file = filtering / "data/cohort_all.jsonl"
    write_rows(input_file, [article])
    save(
        input_file.parent / "cohort_manifest.json",
        dict(
            complete=True,
            cohort_sha256=sha(input_file),
            cohort_n=1,
            search_pool_n=1,
            download_counts={"eligible_metadata_candidate": 1},
        ),
    )
    run("download_and_filtration/run.py", "prepare", "--run-dir", filtering)
    assert load(filtering / "request_preview/plan.json")["requests"] == 1

    filtered = work / "filtered.jsonl"
    write_rows(filtered, [dict(pmcid=CASE, title="Invented example", content=cleaned)])
    run(
        "ehr_creation/run.py",
        "prepare",
        "--source",
        filtered,
        "--cohort",
        "parent",
        "--run-dir",
        work / "creation",
    )
    constructed = work / "constructed.jsonl"
    write_rows(constructed, [dict(pmcid=CASE, case_report=cleaned, generated_ehr=EHR)])
    run(
        "error_pipeline/run.py",
        "prepare",
        "--source",
        constructed,
        "--preset",
        "parent",
        "--run-dir",
        work / "correction",
    )
    corrected = work / "corrected.jsonl"
    write_rows(
        corrected,
        [
            dict(
                pmcid=CASE,
                case_report=cleaned,
                generated_ehr_after_correction=EHR,
                operating_room_surgery=0,
            )
        ],
    )
    run(
        "task_labeling/run.py",
        "prepare",
        "--source",
        corrected,
        "--tasks",
        "text",
        "--run-dir",
        work / "labels",
    )
    labels = work / "labels/dataset"
    assert next(rows(labels / "task_labels.jsonl"))["textual_discharge_diagnoses"] == [
        DIAGNOSIS
    ]

    forecast = work / "forecast"
    run(
        "zero_shot/run.py",
        "prepare",
        "--source",
        corrected,
        "--settings",
        "gpt-6.2-sol:medium",
        "--tasks",
        "aof",
        "diagnosis_text",
        "conclusions",
        "--run-dir",
        forecast,
    )
    manifest = load(forecast / "execution/manifest.json")
    for part in manifest["parts"]:
        prompt = next(rows(forecast / part["file"]))["body"]["input"]
        if part["task"] == "conclusions":
            assert DIAGNOSIS in prompt[0]["content"][0]["text"]
        else:
            assert isinstance(prompt, str) and "Illustrative presentation." in prompt
            assert (
                DIAGNOSIS not in prompt and "uneventful illustrative stay" not in prompt
            )
    assert manifest["request_count"] == 3

    local = work / "local_forecast"
    run(
        "zero_shot/run.py",
        "prepare",
        "--source",
        corrected,
        "--settings",
        "google/gemma-4-31B-it:on",
        "google/gemma-4-31B-it:off",
        "--tasks",
        "mortality",
        "conclusions",
        "--run-dir",
        local,
    )
    parts = load(local / "execution/manifest.json")["parts"]
    assert {(part["effort"], part["task"]) for part in parts} == {
        (mode, task) for mode in ("on", "off") for task in ("mortality", "conclusions")
    }
    for part in parts:
        assert part["do_sample"] is True
        assert (part["temperature"], part["top_p"], part["seed"]) == (1.0, 0.95, 54)
        assert part["num_return_sequences"] == part["requests"] == 1
    return labels, xml


def verify_extraction(work, xml):
    provenance = work / "provenance.jsonl"
    write_rows(
        provenance,
        [
            dict(
                pmcid=CASE,
                xml_path=xml.name,
                xml_sha256=sha(xml),
                earliest_publication_lower="2026-07-01",
                earliest_publication_upper="2026-07-01",
            )
        ],
    )
    articles, directory = work / "articles", work / "extraction"
    run(
        "conclusion_labeling/run.py",
        "normalize",
        "--xml-manifest",
        provenance,
        "--xml-root",
        work,
        "--output-dir",
        articles,
    )
    run(
        "conclusion_labeling/run.py",
        "prepare",
        "--articles",
        articles,
        "--run-dir",
        directory,
    )
    manifest = load(directory / "manifest.json")
    (part,) = manifest["parts"]
    folder = (directory / part["file"]).parent
    save(folder / "submission.json", {"id": "example", "input_file_id": "input"})
    findings = {
        "findings": [
            {"statement": "Documenting uncertainty can help.", "evidence": [QUOTE]}
        ]
    }
    batch = {
        "id": "example",
        "input_file_id": "input",
        "endpoint": "/v1/responses",
        "status": "completed",
        "output_file_id": "result",
    }
    reply = {
        "custom_id": CASE,
        "response": {
            "status_code": 200,
            "body": {
                "model": "gpt-6.2-sol",
                "status": "completed",
                "reasoning": {"effort": "medium"},
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": json.dumps(findings)}
                        ],
                    }
                ],
            },
        },
    }
    with patch.object(
        cloud, "api", side_effect=[batch, (json.dumps(reply) + "\n").encode()]
    ):
        cloud.collect(
            directory, part, manifest, "offline", read_response=extraction.parse
        )
    run("conclusion_labeling/run.py", "export", "--run-dir", directory)
    summary = load(directory / "results/manifest.json")
    assert summary["complete"] and summary["evidence_warnings"] == 0


def verify_scoring(work, labels):
    forecasts = work / "forecasts.jsonl"
    write_rows(
        forecasts,
        [
            dict(
                pmcid=CASE,
                model="gpt-6.2-sol",
                effort="medium",
                task="diagnosis_text",
                valid_output=True,
                parsed_prediction=[DIAGNOSIS],
            )
        ],
    )
    judgment = work / "judge"
    run(
        "judges/run.py",
        "prepare",
        "--protocol",
        "diagnosis",
        "--forecasts",
        forecasts,
        "--references",
        labels,
        "--run-dir",
        judgment,
    )
    run("judges/run.py", "evaluate", "--run-dir", judgment)
    out = work / "scores"
    run(
        "model_statistics/run.py",
        "--references",
        labels,
        "--forecasts",
        forecasts,
        "--judges",
        judgment,
        "--output-dir",
        out,
    )
    by_analysis = {
        entry["analysis"]: entry for entry in load(out / "per_model.json")["per_model"]
    }
    assert by_analysis["exact_name"]["micro_f1"] == 1.0
    assert by_analysis["diagnosis"]["unresolved"] == 1
    assert maximum_matching(2, 2, [(0, 0), (0, 1), (1, 0)]) == [(0, 1), (1, 0)]


def verify_benchmark_protocols(work):
    from contextlib import closing
    from judges.pipeline import ledger
    from judges.pipeline.protocols import Judges
    from model_statistics.pipeline.metrics import pod
    from task_labeling.pipeline.dataset import pooled_organ
    from task_labeling.pipeline.scalar_parsers import parse_chat

    from ehr_creation.pipeline.filters import PARENT_HEADERS, PROCEDURE_HEADER
    from zero_shot.pipeline.common import text_sha

    parent = work / "parent-note.jsonl"
    projected = work / "projected-note.jsonl"
    text = "\n".join(f"{heading}:\nExample." for heading in PARENT_HEADERS)
    write_rows(
        parent,
        [
            dict(
                pmcid=CASE,
                generated_ehr_after_correction=text,
                corrected_ehr_sha256=text_sha(text),
            )
        ],
    )
    run(
        "ehr_creation/project_schema.py",
        "--input",
        parent,
        "--output",
        projected,
        "--field",
        "generated_ehr_after_correction",
    )
    record = next(rows(projected))
    assert PROCEDURE_HEADER not in record["generated_ehr_after_correction"]
    assert record["corrected_ehr_sha256"] == text_sha(
        record["generated_ehr_after_correction"]
    )
    route = work / "routing.jsonl"
    write_rows(route, [dict(pmcid=CASE, operating_room_surgery=1)])
    run(
        "zero_shot/run.py",
        "prepare",
        "--source",
        projected,
        "--routing",
        route,
        "--settings",
        "gpt-6.2-sol:medium",
        "--run-dir",
        work / "all-admission",
    )
    assert load(work / "all-admission/execution/manifest.json")["request_count"] == 12

    organ_run = work / "organs"
    run(
        "task_labeling/run.py",
        "prepare",
        "--source",
        work / "corrected.jsonl",
        "--tasks",
        "organ",
        "sepsis",
        "--run-dir",
        organ_run,
    )
    cfg = load(organ_run / "config.json")
    assert set(cfg["tasks"]) == {"ahf", "ali", "aki", "alf", "sepsis"}
    requests = [
        r
        for path in (organ_run / "batches").rglob("requests.jsonl")
        for r in rows(path)
    ]
    assert len(requests) == 5
    for req in requests:
        task = req["custom_id"].split("::")[0]
        assert req["body"]["messages"][1]["content"] == EHR
        raw = {
            "response": {
                "status_code": 200,
                "body": {
                    "model": cfg["expected_response_model"],
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": "-1"}}
                    ],
                },
            }
        }
        assert parse_chat(task, raw, cfg["expected_response_model"]) == (-1, "valid")
    assert pooled_organ([0, -1, 1, 0]) == 1
    result = pod({"a": None, "b": 2, "c": 1, "d": 5}, {"a": None, "b": 3, "c": None})
    assert (result["within_1_day"], result["within_2_days"], result["mae_days"]) == (
        0.5,
        0.5,
        1,
    )
    forecasts, refs, root = work / "insight.jsonl", work / "refs.jsonl", work / "recall"
    write_rows(refs, [dict(pmcid=CASE, statements=["Idea A", "Idea B", "Idea C"])])
    write_rows(
        forecasts,
        [
            dict(
                pmcid=CASE,
                model="model",
                effort=effort,
                task="conclusions",
                valid_output=True,
                statements=items,
            )
            for effort, items in (("first", ["One combined idea"]), ("second", []))
        ],
    )
    run(
        "judges/run.py",
        "prepare",
        "--protocol",
        "conclusions",
        "--forecasts",
        forecasts,
        "--references",
        refs,
        "--run-dir",
        root,
    )
    with closing(ledger.connect(root)) as db, db:
        judges = Judges(root, ledger.meta(db, "config"))
        jobs = list(db.execute("SELECT id,payload FROM jobs"))
        assert len(jobs) == 3
        for key, payload in jobs:
            reference, predicted = json.loads(payload)
            body = judges.body(1, [reference, predicted], 1)
            assert reference in body["input"][1]["content"] and predicted == [
                "One combined idea"
            ]
            flag = judges.parse(1, payload, "0" if reference == "Idea B" else "1", 1)
            db.execute(
                "UPDATE jobs SET result=?,part=NULL WHERE id=?", (json.dumps(flag), key)
            )
        db.execute("UPDATE parts SET collected=1")
    run("judges/run.py", "evaluate", "--run-dir", root)
    total = load(root / "results/metrics.json")["total"]
    assert total["micro_recall"] == 2 / 6 and total["any_match_rate"] == 0.5
    run(
        "model_statistics/run.py",
        "--references",
        refs,
        "--judges",
        root,
        "--output-dir",
        work / "recall-stats",
    )
    result = load(work / "recall-stats/per_model.json")["per_model"]
    assert len(result) == 4 and all(r["reference_count"] == 3 for r in result)
    run("model_statistics/code/insights.py", "--full", root, "--sample-size", "1",
        "--output-dir", work / "recall-check")
    assert len(load(work / "recall-check/recall.json")["rows"]) == 8


def verify_feedback(work):
    from model_statistics.pipeline import inputs, mentions
    from model_statistics.code import agreement, insights

    from external_validation.code.mimic_cohort import PROMPTS

    # Match the prompts used to produce the benchmark labels and forecasts.
    assert PROMPTS == ROOT / "task_labeling/prompts"
    assert sha(PROMPTS / "sepsis.txt") == (
        "75e6fd8fa1f93d2bd14d3309fcbbfd96d55522e3198adc0bb47d2bf2dcb46cc0"
    )
    assert sha(ROOT / "zero_shot/prompts/sepsis.txt") == (
        "7e178f2e3bbc70ec89f9a5ec2f13df051f72e750b189779fcff3a34aeb94606c"
    )

    refs = work / "clinical_labels.csv"
    labels = {CASE: {"sepsis": 0}}
    header = "pmcid,sepsis,ahf,ali,aki,alf\n"
    row = f"{CASE},1,0,1,0,0\n"
    refs.write_text(header + row, encoding="utf-8")
    inputs.apply_hpi_labels(labels, refs)
    assert labels[CASE]["sepsis"] == labels[CASE]["pooled_acute_organ_failure"] == 1
    for body in ("", f"{CASE},2,0,0,0,0\n", row * 2, "PMC123,0,0,0,0,0\n"):
        refs.write_text(header + body, encoding="utf-8")
        try:
            inputs.apply_hpi_labels(labels, refs)
        except ValueError:
            continue
        raise AssertionError("Accepted invalid clinical reference roster.")

    profiles = load(ROOT / "zero_shot/configs/settings.json")["settings"]
    identifiers = load(ROOT / "zero_shot/configs/model_identifiers.json")
    assert len(identifiers) == len(profiles) == 21
    assert profiles["gpt-6.3-astra:high"] == {
        "provider": "openai", "model": "gpt-6.3-astra", "effort": "high"
    }
    assert {(r["requested_model"], r["setting"], r["local_revision"]) for r in identifiers} == {
        (p["model"], p["effort"], p.get("revision", "")) for p in profiles.values()
    }
    fields = {"Chief Complaint": "Planned surgery.", "History of Present Illness": "Pain."}
    assert mentions.surgery_cue(fields)
    fields["Chief Complaint"] = "History of surgery."
    assert not mentions.surgery_cue(fields)
    assert mentions.mentioned(fields, ["Pain due to injury"]) == {"head": {0}, "literal": set()}

    full = work / "full.jsonl"
    values = ["Idea " + str(i) for i in range(6)]
    row = dict(pmcid=CASE, model="model", effort="off", status="scored",
               predicted_items=values, reference_items=["Reference"], reference_flags=[1])
    write_rows(full, [row])
    folder = work / "lengths"
    before = insights.analyze(full, folder, 1)
    assert before[2]["status"] == "pending" and before[3]["micro_recall"] == 1
    capped = work / "capped.jsonl"
    write_rows(capped, [dict(row, predicted_items=values[:5], reference_flags=[0])])
    after = insights.analyze(full, folder, 1, {"first5": capped})
    assert after[2]["exactly_five"] == 1 and after[2]["macro_recall"] == 0
    assert agreement.summarize([(1, 1), (0, 0)], 3)["cohen_kappa"] == 1


def verify_fine_tuning(work):
    """Fine-tuning targets, folds and requests from invented records; no model or GPU."""
    sys.path.insert(0, str(ROOT / "fine_tuning" / "code"))
    import examples as tuning

    labels = dict(
        in_hospital_mortality=0, operating_room_surgery=1, sepsis=-1,
        acute_heart_failure=0, acute_lung_injury=0, acute_kidney_injury=1,
        acute_liver_failure=0, pooled_acute_organ_failure=1,
        postoperative_day_of_discharge=4, icd_10_cm_categories=["I21", "N17"],
        textual_discharge_diagnoses=[DIAGNOSIS],
    )
    rows = []
    for i in range(10):
        row = dict(pmcid=f"PMC90000001{i}", ehr=EHR, **labels)
        if i % 2:
            row.update(operating_room_surgery=0, postoperative_day_of_discharge=None)
        rows.append(row)
    write_rows(work / "tuning.jsonl", rows)
    with (work / "tuning.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
    records = tuning.load(work / "tuning.jsonl")
    assert records == tuning.load(work / "tuning.csv")

    first, second = records[0]["labels"], records[1]["labels"]
    assert tuning.target("S3", first) is None and tuning.target("S9", first) == "4"
    assert tuning.target("S9", second) == "None" and tuning.target("S2", second) == "0"
    assert tuning.target("S10", first) == "I21, N17" and tuning.target("S11", first) == DIAGNOSIS
    ids = [r["pmcid"] for r in records]
    items = tuning.examples(records, ids)
    assert len(items) == 10 * 10 and not tuning.DROPPED_UNPARSEABLE
    assert all(DIAGNOSIS not in e["prompt"] and "Brief Hospital Course" not in e["prompt"] for e in items)
    requests = tuning.inference_items(records, ids)
    assert len(requests) == 10 * 11 + 5
    assert sum(r["task"] == "pod_positive" for r in requests) == 5

    roster = work / "later.txt"
    roster.write_text("\n".join(ids[:3]) + "\n", encoding="utf-8")
    folds = tuning.holdout_folds(records, roster)
    tuning.write_folds(folds, work / "folds.csv")
    assert tuning.read_folds(work / "folds.csv") == folds
    assert tuning.split_ids(folds, 0) == (ids[3:], ids[:3])
    assert tuning.note_ids(records, None, f"list:{roster}") == ids[:3]
    shuffled = tuning.shuffled_labels(records, ids, seed=1)
    assert sorted(map(json.dumps, shuffled.values())) == sorted(json.dumps(r["labels"]) for r in records)


def verify_error_analysis(work):
    """Error-analysis tools on invented forecasts and judge rows; no API calls."""
    ids = [f"PMC90000001{i}" for i in range(10)]
    for name, flip in (("first", 0), ("second", 1)):
        forecast_rows, judged = [], []
        for i, pmcid in enumerate(ids):
            base = dict(pmcid=pmcid, model=name, effort="off", valid_output=True)
            for task in ("major_surgery", "mortality", "sepsis", "aof", "ahf", "ali", "aki", "alf"):
                forecast_rows.append(dict(base, task=task, parsed_prediction=(i + flip) % 2, p1=(i + 1) / 20))
            forecast_rows.append(dict(base, task="icd_codes", parsed_prediction=["I21", "J18"][:1 + flip]))
            forecast_rows.append(dict(base, task="pod_all", parsed_prediction=None if i % 2 else 4))
            miss = flip and i % 2
            judged.append(dict(pmcid=pmcid, model=name, effort="off", status="scored",
                               predicted_items=["Illustrative finding", DIAGNOSIS][::-1],
                               reference_items=[DIAGNOSIS], predicted_count=2, reference_count=1,
                               tp=0 if miss else 1, fp=2 if miss else 1, fn=1 if miss else 0,
                               matches=[] if miss else [[0, 0, 2]]))
        write_rows(work / f"{name}.jsonl", forecast_rows)
        write_rows(work / f"{name}_judged.jsonl", judged)
    cohort = work / "tuning.jsonl"
    pair = ("--first", f"first={work / 'first.jsonl'}", "--first-judge", work / "first_judged.jsonl",
            "--second", f"second={work / 'second.jsonl'}", "--second-judge", work / "second_judged.jsonl")
    run("error_analysis/run.py", "outcomes", "--cohort", cohort,
        "--forecasts", f"first={work / 'first.jsonl'}", "--forecasts", f"second={work / 'second.jsonl'}",
        "--pair", "first,second", "--judge", f"first={work / 'first_judged.jsonl'}",
        "--judge", f"second={work / 'second_judged.jsonl'}", "--out", work / "outcomes")
    result = load(work / "outcomes/results.json")
    assert result["mortality"]["first"]["fp"] == 5 and result["aof"]["second"]["fn"] == 5
    recovered = [sum(v[i] for v in result["dx"]["second"].values()) for i in (0, 1)]
    assert "sepsis" not in result and recovered == [5, 10]

    run("error_analysis/run.py", "typing", "prepare", "--cohort", cohort, *pair, "--run-dir", work / "typing")
    requests = list(rows(work / "typing/requests.jsonl"))
    assert len(requests) == 30 and sum(r["custom_id"].startswith("icd__second__") for r in requests) == 10
    assert all(DIAGNOSIS in r["body"]["input"] for r in requests if r["custom_id"].startswith("dx__"))

    run("error_analysis/run.py", "blinded", "sample", "--cohort", cohort, *pair, "--out", work / "blinded")
    key = list(rows(work / "blinded/key.jsonl"))
    shown = [line for line in (work / "blinded/chunk_01.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(key) == len(shown) == 20 and not any('"first' in s or '"second' in s for s in shown)
    write_rows(work / "labels.jsonl", [dict(id=k["id"], category="real_error", evidence="", reason="",
                                            confidence="high", prediction="") for k in key])
    run("error_analysis/run.py", "blinded", "report", "--out", work / "blinded", "--labels", work / "labels.jsonl")
    assert len(load(work / "blinded/labels_merged.json")) == 20

    run("error_analysis/run.py", "mechanics", "--cohort", cohort, "--forecasts", f"first={work / 'first.jsonl'}",
        "--forecasts", f"second={work / 'second.jsonl'}", "--pair", "first,second", "--out", work / "mechanics")
    assert "first_only_FP': 5" in (work / "mechanics/mechanics.txt").read_text(encoding="utf-8")


def main():
    with TemporaryDirectory(prefix="acl_review_") as temporary:
        work = Path(temporary)
        verify_empty_cohort(work)
        labels, xml = verify_preparation(work)
        verify_extraction(work, xml)
        verify_scoring(work, labels)
        verify_benchmark_protocols(work)
        verify_feedback(work)
        verify_fine_tuning(work)
        verify_error_analysis(work)
    print("Offline artifact checks passed.")


if __name__ == "__main__":
    main()
