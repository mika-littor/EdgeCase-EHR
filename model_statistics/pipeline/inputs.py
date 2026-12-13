"""Load audited exports or standalone benchmark rows."""

import re
from collections import defaultdict
from judges.pipeline.ledger import data_rows, item_list
from judges.pipeline.protocols import PROTOCOLS
from zero_shot.pipeline.common import load, sha
from zero_shot.pipeline.inputs import CONFIG, source_file

from . import metrics, recovery

PROFILES = load(CONFIG)["settings"]
MODELS_BY_KEY = {
    profile.get(
        "model_key", re.sub(r"[^A-Za-z0-9]+", "_", profile["model"])
    ).lower(): profile["model"]
    for profile in PROFILES.values()
}


def case_id(row):
    case = row.get("pmcid", row.get("case"))
    if not isinstance(case, str) or not re.fullmatch(r"PMC[0-9]+", case):
        raise ValueError(f"Invalid PMCID: {case!r}")
    return case


def references(path):
    actual = source_file(path)
    digest = sha(actual)
    labels = {}
    for row in data_rows(actual):
        case = case_id(row)
        if case in labels:
            raise ValueError(f"Duplicate reference for {case}.")
        labels[case] = {
            key: value
            for key, value in row.items()
            if key not in {"ehr", "case_report", "generated_ehr_after_correction"}
        }
    if not labels:
        raise ValueError("The reference cohort is empty.")
    if sha(actual) != digest:
        raise ValueError(f"Reference file changed while reading: {actual}")
    return labels, {"file": str(actual), "sha256": digest}


def apply_hpi_labels(labels, path, *, sepsis_only=False):
    """Join the five HPI labels or the later standalone R.4 export by PMCID."""
    tasks = ("sepsis",) if sepsis_only else ("sepsis", "ahf", "ali", "aki", "alf")
    digest = sha(path)
    seen = set()
    for row in data_rows(path):
        case = case_id(row)
        if case not in labels or case in seen:
            raise ValueError(f"Unexpected or repeated HPI reference: {case}")
        seen.add(case)
        values = {key.lower(): value for key, value in row.items()}
        label = labels[case]
        for task in tasks:
            column = metrics.BINARY[task]
            if column not in values and task not in values:
                raise ValueError(f"Missing {task} label for {case}.")
            value = values[column] if column in values else values[task]
            label[column] = metrics.binary_reference(task, {column: value})
        if sepsis_only:
            continue
        label.pop(metrics.BINARY["aof"], None)
        label[metrics.BINARY["aof"]] = metrics.binary_reference("aof", label)
    if seen != labels.keys():
        raise ValueError("Revised HPI labels must cover the entire reference cohort.")
    check_file(path, digest)
    return {"file": str(path), "sha256": digest}


def setting(row):
    identifier = row.get("custom_id", row.get("id", ""))
    model = row.get("model") or row.get("model_key") or identifier.split("__", 1)[0]
    effort = (
        row.get("effort") or row.get("reasoning_effort") or row.get("reasoning_setting")
    )
    if (
        not isinstance(model, str)
        or not model
        or not isinstance(effort, str)
        or not effort
    ):
        raise ValueError(
            "Each forecast or judgment needs a model and reasoning setting."
        )
    return MODELS_BY_KEY.get(model.lower(), model), effort


def forecast_file(source):
    if source.is_file():
        return source, None, []
    root = source.parent if source.name == "results" else source
    folder = root / "results"
    manifest = load(folder / "manifest.json", {})
    execution = load(root / "execution" / "manifest.json", {})
    planned = {(part["task"], *setting(part)) for part in execution.get("parts", [])}
    target = folder / "forecasts.jsonl"
    if not manifest.get("forecast_sha256") or not target.is_file():
        raise ValueError(f"No verifiable forecast export found in {source}.")
    return target, manifest["forecast_sha256"], planned


def check_file(path, expected):
    actual = sha(path)
    if expected is not None and actual != expected:
        raise ValueError(f"Input hash mismatch: {path}")
    return actual


def insert(groups, key, case, entry, cohort):
    if case not in cohort:
        raise ValueError(f"{case} is outside the reference cohort.")
    group = groups[key]
    if case in group:
        raise ValueError(f"Duplicate row for {case} in {key}.")
    group[case] = entry


def value_for(task, row, model, strict):
    valid = row.get("valid_output")
    if type(valid) is not bool:
        raise ValueError("Each forecast needs an explicit valid_output flag.")
    recovered = False
    if valid:
        value = (
            row["statements"]
            if task == "conclusions" and "statements" in row
            else row["parsed_prediction"]
        )
    elif not strict and task != "conclusions":
        value = recovery.recover_prediction(task, row, model)
        if value is recovery.ABSTAIN:
            return None, False, False
        recovered = True
    else:
        return None, False, False
    if task in metrics.BINARY and (type(value) is not int or value not in (0, 1)):
        raise ValueError(f"Invalid binary prediction for {task}.")
    if (
        task in metrics.POD
        and value is not None
        and (type(value) is not int or value < 0)
    ):
        raise ValueError(f"Invalid POD outcome for {task}.")
    if task in (*metrics.SET_TASKS, "conclusions"):
        value = item_list(value)
    return value, True, recovered


def forecasts(paths, cohort, strict):
    groups, files = defaultdict(dict), []
    for source in paths:
        path, expected, planned = forecast_file(source)
        digest = check_file(path, expected)
        for key in planned:
            groups.setdefault(key, {})
        for row in data_rows(path):
            task, case = row["task"], case_id(row)
            model, effort = setting(row)
            if task not in metrics.TASKS:
                raise ValueError(f"Unknown forecasting task: {task}")
            try:
                entry = value_for(task, row, model, strict)
            except (ValueError, KeyError) as error:
                raise ValueError(f"{case} {task} {model}:{effort}: {error}") from error
            insert(groups, (task, model, effort), case, entry, cohort)
        check_file(path, digest)
        files.append({"file": str(path), "sha256": digest})
    return groups, files


def judgments(paths, cohort):
    groups, files = defaultdict(dict), []
    for source in paths:
        folder = source / "results" if (source / "results").is_dir() else source
        report = load(folder / "metrics.json")
        if not report or report["protocol"] not in PROTOCOLS:
            raise ValueError(f"Expected results from a model judge run: {source}")
        path = folder / "forecasts_judged.jsonl"
        digest = check_file(path, report["sha256"][path.name])
        for row in data_rows(path):
            insert(
                groups, (report["protocol"], *setting(row)), case_id(row), row, cohort
            )
        check_file(path, digest)
        files.append(
            {
                "protocol": report["protocol"],
                "file": str(path),
                "sha256": digest,
                "complete": report["complete"],
            }
        )
    return groups, files
