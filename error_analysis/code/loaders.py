"""Load forecast exports and diagnosis-judge outputs, and decode their answers."""

import ast
import json
from pathlib import Path

import examples as E  # fine_tuning/code: cohort loader and admission projection

BINARY = {
    "major_surgery": "operating_room_surgery",
    "mortality": "in_hospital_mortality",
    "sepsis": "sepsis",
    "aof": "pooled_acute_organ_failure",
    "ahf": "acute_heart_failure",
    "ali": "acute_lung_injury",
    "aki": "acute_kidney_injury",
    "alf": "acute_liver_failure",
}
HEADLINE = ["major_surgery", "mortality", "sepsis", "aof"]


def cohort(path):
    """Cohort records {pmcid, ehr, labels}; any format the fine-tuning stage accepts."""
    return E.load(path)


def admission(record):
    return E.admission(record)


def spec(text):
    """Split NAME=PATH or NAME=PATH#MODEL:EFFORT."""
    name, _, rest = text.partition("=")
    if not name or not rest:
        raise SystemExit(f"Expected NAME=PATH or NAME=PATH#MODEL:EFFORT, got {text!r}.")
    path, _, setting = rest.partition("#")
    return name, Path(path), setting or None


def _file(path, candidates):
    if not path.is_dir():
        return path
    for name in candidates:
        if (path / name).is_file():
            return path / name
    raise SystemExit(f"{path} holds none of {', '.join(candidates)}.")


def _rows(path, setting):
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if setting is None:
        return rows
    model, _, effort = setting.rpartition(":")
    chosen = [r for r in rows if r.get("model") == model and str(r.get("effort")) == effort]
    if not chosen:
        raise SystemExit(f"{path} has no rows for model {model!r} with effort {effort!r}.")
    return chosen


def _unique(rows, key, path):
    out = {}
    for row in rows:
        k = key(row)
        if k in out:
            raise SystemExit(f"{path} has two rows for {k}. Select one setting with #MODEL:EFFORT.")
        out[k] = row
    return out


def forecasts(text):
    """(name, {(task, pmcid): row}) from a forecast export or a run folder."""
    name, path, setting = spec(text)
    path = _file(path, ["results/forecasts.jsonl", "forecasts.jsonl"])
    return name, _unique(_rows(path, setting), lambda r: (r["task"], r["pmcid"]), path)


def judged(text):
    """(name, {pmcid: row}) from a diagnosis-judge run or its forecasts_judged.jsonl."""
    name, path, setting = spec(text)
    path = _file(path, ["results/forecasts_judged.jsonl", "forecasts_judged.jsonl"])
    rows = [r for r in _rows(path, setting) if r.get("task", "diagnosis_text") == "diagnosis_text"]
    return name, _unique(rows, lambda r: r["pmcid"], path)


def usable(row):
    return row is not None and str(row.get("valid_output")).lower() == "true"


def parsed(row):
    value = row.get("parsed_prediction")
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                return ast.literal_eval(text)
            except Exception:  # literal_eval raises several types on malformed text
                return None
        return text
    return value


def binary(row):
    """The decoded 0/1 answer, or None when the answer is unusable."""
    if not usable(row):
        return None
    try:
        value = int(parsed(row))
    except (TypeError, ValueError):
        return None
    return value if value in (0, 1) else None


def categories(row):
    """Predicted three-character ICD-10-CM categories in order, or None when unusable."""
    value = parsed(row) if usable(row) else None
    if not isinstance(value, list):
        return None
    return [str(x).strip().upper().replace(".", "")[:3] for x in value]


def matched(row):
    """(predicted indices, reference indices) the judge matched."""
    pairs = row.get("matches") or []
    return {m[0] for m in pairs}, {m[1] for m in pairs}


def errors(row):
    """Indices of missed reference items and of unmatched predicted items."""
    predicted, reference = matched(row)
    missed = [i for i in range(len(row["reference_items"])) if i not in reference]
    extra = [i for i in range(len(row["predicted_items"])) if i not in predicted]
    return missed, extra


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def pct(x):
    return f"{100 * x:.1f}"


class Report:
    """Markdown lines with pipe tables."""

    def __init__(self):
        self.lines = []

    def add(self, text):
        self.lines.append(text)

    def table(self, head, rows):
        self.lines.append("| " + " | ".join(head) + " |")
        self.lines.append("|" + "---|" * len(head))
        for row in rows:
            self.lines.append("| " + " | ".join(str(x) for x in row) + " |")
        self.lines.append("")

    def text(self):
        return "\n".join(self.lines)
