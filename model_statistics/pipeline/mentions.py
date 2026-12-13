"""Admission cue screens and reference-level recall after clinical matching."""

from collections import Counter
import re
import unicodedata

from judges.pipeline.ledger import data_rows, item_list
from judges.pipeline.scoring import divide
from zero_shot.pipeline.inputs import admission_record
from zero_shot.pipeline.sections import sections
from . import metrics, sensitivity


surgery = (
    r"(?:surgery|operations?|operative (?:treatment|management|intervention|repair)|"
    r"surgical (?:intervention|management|repair|treatment|resection|excision|exploration|procedure|debridement)|"
    r"(?:operating|operation) (?:room|theat(?:er|re))|"
    r"(?:[A-Za-z]{3,}(?:ectomy|otomy|ostomy|plasty|rrhaphy|desis))|"
    r"resection|excision|debridement|amputation|transplant(?:ation)?|cesarean(?: section| delivery)?|"
    r"caesarean(?: section| delivery)?|ORIF|CABG|VATS|(?:open|internal|plate|intramedullary) fixation|"
    r"(?:valve|hip|knee|joint) replacement|(?:hernia|valve|tendon|ligament|aneurysm|open|robotic|laparoscopic) repair|"
    r"(?:spinal|lumbar|cervical|thoracic) fusion|(?:breast|flap|vascular) reconstruction)"
)
term = rf"\b{surgery}\b"
prior = re.compile(r"\b(?:history of|status post|s/p|at (?:an |the )?outside (?:hospital|institution)|at the referring hospital|"
                   r"(?:days?|weeks?|months?|years?) (?:earlier|prior|ago|before)|previously (?:underwent|had)|"
                   r"(?:prior|previous) (?:surger\w+|operations?|procedures?))\b", re.I)
blocked = re.compile(r"\b(?:declined|cancelled|canceled|deferred|refused|ruled out|contraindicated|"
                     r"non[- ]operative|without surgery|no surgery|not (?:a )?(?:candidate|recommended|indicated|planned))\b", re.I)
plan = re.compile(
    rf"(?:\b(?:admitted|presented|presenting|referred|transferred|scheduled|booked|listed|planned|recommended|"
    rf"opted|consented|selected|slated|prepared|arrived|admission|presenting|taken)\b[^.;!?]{{0,85}}{term}"
    rf"|\b(?:elective|emergency|urgent|scheduled|planned|recommend(?:ed|ation for)|decision (?:to|for))\b[^.;!?]{{0,38}}{term}"
    rf"|{term}[^.;!?]{{0,55}}\b(?:was|were|is|had been|would be)\s+(?:planned|recommended|scheduled|offered|indicated|decided)"
    rf"|\b(?:plan(?:ned)? to|agreed to|would)\s+undergo\b[^.;!?]{{0,60}}{term})", re.I
)
done = re.compile(
    rf"\b(?:underwent|proceeded (?:to|with)|was taken for|received|was treated (?:with|by))\b[^.;!?]{{0,72}}{term}"
    rf"|{term}[^.;!?]{{0,64}}\b(?:was|were|had been)\s+(?:performed|carried out|completed|done)\b", re.I
)
sentences = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|[\n;]+")


def surgery_cue(fields):
    for heading in ("Chief Complaint", "History of Present Illness"):
        for sentence in sentences.split(fields[heading]):
            if prior.search(sentence) or blocked.search(sentence):
                continue
            if plan.search(sentence) or (heading == "History of Present Illness" and done.search(sentence)):
                return True
    return False


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))

tail = re.compile(r"\s*[(\[]|,\s+|\s+(?:due to|secondary to|complicated by|in the setting of|associated with|"
                  r"caused by|attributed to|related to|with|following|after|status post|from|confirmed by)\b", re.I)


def mentioned(fields, refs):
    blocks = [" " + normalize(fields[key]) + " " for key in ("Chief Complaint", "History of Present Illness")]

    def has(name):
        name = normalize(name)
        return bool(name) and any(f" {name} " in block for block in blocks)

    literal = {j for j, ref in enumerate(refs) if has(ref)}
    head = literal | {j for j, ref in enumerate(refs) if has(tail.split(ref, maxsplit=1)[0])}
    return {"literal": literal, "head": head}


def analyze(paths, labels, forecasts, judges, confirmed):
    # The temporal screen already verifies coverage and note boundaries.
    surgery_cases = set()
    names = {}
    for path in paths:
        for row in data_rows(path):
            case = row["pmcid"]
            fields, _ = sections(admission_record(row)[0]["admission_note"])
            if surgery_cue(fields):
                surgery_cases.add(case)
            if "textual_discharge_diagnoses" in labels[case]:
                names[case] = mentioned(fields, item_list(labels[case]["textual_discharge_diagnoses"]))
    if confirmed:
        for row in data_rows(confirmed):
            case = row["pmcid"]
            if case not in labels or metrics.binary_reference("major_surgery", labels[case]) != 1:
                raise ValueError("Confirmed operations require surgery-positive cohort cases.")
            surgery_cases.add(case)
    surgery_groups = {key: group for key, group in forecasts.items() if key[0] == "major_surgery"}
    rows = []
    for name, subset in (("cue_present", surgery_cases), ("cue_absent", labels.keys() - surgery_cases)):
        rows.extend(sensitivity.subgroup_statistics(labels, surgery_groups, subset, name))
    for (protocol, model, effort), group in judges.items():
        if protocol != "diagnosis":
            continue
        counts = Counter()
        for case, result in group.items():
            if result["status"] != "scored":
                continue
            refs = item_list(labels[case]["textual_discharge_diagnoses"])
            if refs != result["reference_items"]:
                raise ValueError("Judge and label references must agree in content and order.")
            picked = {j for i, j in result["matches"]}
            if len(picked) != result["tp"] or not picked <= set(range(len(refs))):
                raise ValueError("Inconsistent one-to-one diagnosis matching.")
            counts.update(recovered=len(picked), references=len(refs), judged=1)
            for rule, subset in names[case].items():
                counts[rule + "_refs"] += len(subset)
                counts[rule + "_tp"] += len(picked & subset)
        for rule in ("literal", "head"):
            n, tp = counts[rule + "_refs"], counts[rule + "_tp"]
            rows.append(dict(model=model, effort=effort, rule=rule, judged=counts["judged"],
                             references=counts["references"], named=n, named_tp=tp,
                             recall=divide(counts["recovered"], counts["references"]),
                             named_recall=divide(tp, n),
                             unnamed_recall=divide(counts["recovered"] - tp, counts["references"] - n)))
    ranks = {}
    for rule in ("literal", "head"):
        pairs = [(r["recall"], r["unnamed_recall"]) for r in rows if r.get("rule") == rule
                 and r["unnamed_recall"] is not None and r["judged"] == len(labels)]
        if len(pairs) > 1 and all(len(set(col)) > 1 for col in zip(*pairs)):
            from scipy.stats import spearmanr
            ranks[rule] = float(spearmanr(*zip(*pairs)).statistic)
    return dict(surgery_cue_cases=len(surgery_cases), includes_reviewed_operations=bool(confirmed),
                reference_mentions={rule: sum(len(v[rule]) for v in names.values())
                                    for rule in ("literal", "head")},
                admissions_with_mentions={rule: sum(bool(v[rule]) for v in names.values())
                                          for rule in ("literal", "head")},
                recall_rank_spearman=ranks, rows=rows)
