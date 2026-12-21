"""Cohort, prompts, targets, folds and splits for supervised fine-tuning.

Prompts, admission notes and strict output parsing come from the zero-shot stage, so the
fine-tuned models see the same inputs as the zero-shot runs, byte for byte.
"""
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[1]

from judges.pipeline.ledger import item_list  # noqa: E402
from model_statistics.pipeline.metrics import integer  # noqa: E402
from zero_shot.pipeline.common import text_sha  # noqa: E402
from zero_shot.pipeline.inputs import admission_record, records, source_file  # noqa: E402
from zero_shot.pipeline.predictions import parse as strict_parse  # noqa: E402

# Prompt ID -> (zero-shot task name, prompt file, reference field)
TASKS = {
    "S1": ("mortality", "mortality", "in_hospital_mortality"),
    "S2": ("major_surgery", "major_surgery", "operating_room_surgery"),
    "S3": ("sepsis", "sepsis", "sepsis"),
    "S4": ("ahf", "ahf", "acute_heart_failure"),
    "S5": ("ali", "ali", "acute_lung_injury"),
    "S6": ("aki", "aki", "acute_kidney_injury"),
    "S7": ("alf", "alf", "acute_liver_failure"),
    "S8": ("aof", "aof", "pooled_acute_organ_failure"),
    "S9": ("pod_all", "pod", "postoperative_day_of_discharge"),
    "S10": ("icd_codes", "icd_codes", "icd_10_cm_categories"),
    "S11": ("diagnosis_text", "diagnosis_text", "textual_discharge_diagnoses"),
}
PIDS = list(TASKS)
BINARY = PIDS[:8]
TASK_OF = {pid: t[0] for pid, t in TASKS.items()}
FIELD = {pid: t[2] for pid, t in TASKS.items()}
LIST_FIELDS = ("icd_10_cm_categories", "textual_discharge_diagnoses")
# Read exactly as zero_shot/pipeline/inputs.py does (text mode, no strip).
PROMPTS = {pid: (ROOT / "zero_shot" / "prompts" / f"{f}.txt").read_text(encoding="utf-8")
           for pid, (_, f, _) in TASKS.items()}
PROMPT_SHA = {pid: text_sha(p) for pid, p in PROMPTS.items()}

DISCHARGE_HEADING = re.compile(
    r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(Pertinent Results|Brief Hospital Course|Discharge Diagnosis)(?:\*\*)?\s*:")


NOT_LABELS = {"pmcid", "ehr", "case_report", "generated_ehr_after_correction", "admission_note"}


def normalize(labels):
    """Typed reference values from JSON or CSV cells. Other fields are kept as they are."""
    out = dict(labels)
    for pid in PIDS:
        field = FIELD[pid]
        value = labels[field]
        if field in LIST_FIELDS:
            out[field] = [] if value in (None, "") else item_list(value)
        elif field == "postoperative_day_of_discharge":
            out[field] = None if value in (None, "", "None", "null") else integer(value)
        else:
            out[field] = integer(value)
    return out


def load(path):
    """Cohort records {pmcid, ehr, labels}, sorted by PMCID as in the baselines.

    Accepts a JSON list of {pmcid, ehr, labels} records, or the benchmark schema used by the
    other stages: a completed task-labeling dataset folder, or CSV/JSONL with pmcid, ehr and the
    reference fields."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        with open(path, encoding="utf-8") as f:
            rows = [dict(pmcid=r["pmcid"], ehr=r["ehr"], labels=r["labels"]) for r in json.load(f)]
    else:
        rows = [dict(pmcid=r["pmcid"], ehr=r.get("ehr", r.get("generated_ehr_after_correction")),
                     labels={k: v for k, v in r.items() if k not in NOT_LABELS})
                for r in records(source_file(path))]
    for r in rows:
        r["labels"] = normalize(r["labels"])
    rows.sort(key=lambda r: r["pmcid"])
    if not rows or len({r["pmcid"] for r in rows}) != len(rows):
        raise ValueError("Expected a nonempty cohort with unique PMCIDs.")
    return rows


def target(pid, labels):
    """Target string for one prompt, or None if the note is excluded for this target."""
    v = labels[FIELD[pid]]
    if pid in BINARY:
        if v == -1:
            return None
        if v not in (0, 1):
            raise ValueError(f"{pid}: unexpected label {v!r}")
        return str(v)
    if pid == "S9":
        if v is None:
            return "None"
        if v == -1:
            return None
        if v < 0:
            raise ValueError(f"S9: unexpected day {v!r}")
        return str(v)
    if pid == "S10":
        return ", ".join(v) if v else "None"
    if pid == "S11":
        return "\n".join(v) if v else "None"
    raise KeyError(pid)


def admission(record):
    note = admission_record({"pmcid": record["pmcid"], "ehr": record["ehr"]})[0]["admission_note"]
    check_input(note)
    return note


def check_input(text):
    m = DISCHARGE_HEADING.search(text)
    if m:
        raise AssertionError(f"discharge heading in model input: {m.group(1)}")


def fill(pid, note):
    text = PROMPTS[pid].replace("{admission_note}", note)
    check_input(text)
    return text


def outer_folds(records, n_folds=5, seed=42):
    """pmcid -> outer fold: KFold(5, shuffle=True, random_state=42) over PMCID-sorted records,
    the same assignment as the TF-IDF baselines (baselines/run.py)."""
    from sklearn.model_selection import KFold
    ids = sorted(r["pmcid"] for r in records)
    fold = {}
    for k, (_, test) in enumerate(KFold(n_folds, shuffle=True, random_state=seed).split(ids)):
        for i in test:
            fold[ids[i]] = k
    return fold


def holdout_folds(records, roster):
    """pmcid -> fold for a fixed holdout: fold 0 = the listed notes, fold 1 = the rest."""
    listed = set(Path(roster).read_text(encoding="utf-8-sig").split())
    ids = {r["pmcid"] for r in records}
    if not listed or not listed < ids:
        raise ValueError("The holdout roster must be a nonempty proper subset of the cohort.")
    return {i: 0 if i in listed else 1 for i in sorted(ids)}


def write_folds(folds, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pmcid", "outer_fold"])
        w.writerows(sorted(folds.items()))


def read_folds(path):
    """pmcid -> outer fold, from a file written by `run.py folds`."""
    lines = Path(path).read_text().split()
    if not lines or lines[0] != "pmcid,outer_fold":
        raise ValueError(f"{path} is not a fold file (header pmcid,outer_fold)")
    return {p: int(k) for p, k in (line.split(",") for line in lines[1:])}


def split_ids(folds, k):
    """(training-split ids, held-out ids) for outer fold k."""
    train = sorted(p for p, f in folds.items() if f != k)
    test = sorted(p for p, f in folds.items() if f == k)
    return train, test


def validation_split(records, train_ids, frac=0.15, seed=0):
    """Hold out `frac` of a training split, stratified by surgery. Returns (fit_ids, val_ids)."""
    from sklearn.model_selection import train_test_split
    surgery = {r["pmcid"]: r["labels"]["operating_room_surgery"] for r in records}
    ids = sorted(train_ids)
    fit, val = train_test_split(ids, test_size=frac, stratify=[surgery[i] for i in ids],
                                random_state=seed)
    return sorted(fit), sorted(val)


def note_ids(records, folds, notes):
    """PMCIDs for a note selection: all | test:K | val:K | list:PATH (one PMCID per line)."""
    if notes == "all":
        return [r["pmcid"] for r in records]
    if notes.startswith("list:"):
        listed = set(Path(notes[5:]).read_text(encoding="utf-8-sig").split())
        ids = [r["pmcid"] for r in records if r["pmcid"] in listed]
        if len(ids) != len(listed):
            raise ValueError(f"{len(listed) - len(ids)} listed PMCIDs are not in the cohort")
        return ids
    kind, k = notes.split(":")
    if folds is None:
        raise ValueError(f"--notes {notes} needs --folds")
    train, test = split_ids(folds, int(k))
    return {"test": test, "val": validation_split(records, train)[1]}[kind]


def shuffled_labels(records, ids, seed):
    """Shuffled-label control: note i gets the whole label record of note pi(i), pi a
    permutation of `ids` (the training split). Joint label structure is kept."""
    ids = sorted(ids)
    perm = ids[:]
    random.Random(seed).shuffle(perm)
    by = {r["pmcid"]: r["labels"] for r in records}
    return {i: by[j] for i, j in zip(ids, perm)}


def round_trips(pid, t, lab):
    """True if the strict zero-shot parser reads target string `t` back as the label."""
    try:
        return strict_parse(TASK_OF[pid], t) == lab[FIELD[pid]]
    except ValueError:
        return False


# Targets left out because the strict parser cannot read them back (in the benchmark, one
# diagnosis list whose item "2:1 atrial flutter" parses as a list marker).
# examples() records every such drop here as (pmcid, pid).
DROPPED_UNPARSEABLE = []


def examples(records, ids, pids=PIDS, labels=None):
    """Training examples for notes `ids`: dicts with pmcid, pid, task, prompt, target.
    Notes with label -1 for a target are dropped for that target, and so are targets that do
    not round-trip through the strict parser. `labels` overrides the records' labels
    (shuffled-label control)."""
    by = {r["pmcid"]: r for r in records}
    out = []
    for i in sorted(ids):
        note = admission(by[i])
        lab = labels[i] if labels is not None else by[i]["labels"]
        for pid in pids:
            t = target(pid, lab)
            if t is None:
                continue
            if not round_trips(pid, t, lab):
                DROPPED_UNPARSEABLE.append((i, pid))
                continue
            out.append({"pmcid": i, "pid": pid, "task": TASK_OF[pid], "prompt": fill(pid, note),
                        "target": t})
    return out


def inference_items(records, ids, pids=PIDS, pod_positive=True):
    """Inference requests, as in the zero-shot runs: every note for every prompt (eligibility
    is applied at scoring), plus the surgery-positive postoperative-day arm (pod_positive)."""
    by = {r["pmcid"]: r for r in records}
    out = []
    for i in sorted(ids):
        note = admission(by[i])
        for pid in pids:
            out.append({"pmcid": i, "pid": pid, "task": TASK_OF[pid], "prompt": fill(pid, note)})
            if pid == "S9" and pod_positive and by[i]["labels"]["operating_room_surgery"] == 1:
                out.append({"pmcid": i, "pid": pid, "task": "pod_positive",
                            "prompt": fill(pid, note)})
    return out


def references(records, ids, path):
    """Write a reference JSONL for model_statistics/run.py, restricted to `ids`."""
    keep = set(ids)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            if r["pmcid"] in keep:
                f.write(json.dumps({"pmcid": r["pmcid"], **r["labels"]}, ensure_ascii=False) + "\n")
