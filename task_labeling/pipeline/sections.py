"""Extract the note sections used by surgery and textual diagnosis labeling."""

import re

HEADERS = [
    "Allergies",
    "Chief Complaint",
    "Major Surgical or Invasive Procedure",
    "History of Present Illness",
    "Past Medical History",
    "Social History",
    "Family History",
    "Physical Exam",
    "Pertinent Results",
    "Brief Hospital Course",
    "Medications on Admission",
    "Discharge Diagnosis",
]


def sections(text):
    pat = (
        r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?("
        + "|".join(map(re.escape, HEADERS))
        + r")(?:\*\*)?\s*:\s*"
    )
    hits = list(re.finditer(pat, text))
    out = {}
    duplicates = []
    for i, m in enumerate(hits):
        name = next(h for h in HEADERS if h.lower() == m[1].lower())
        if name in out:
            duplicates.append(name)
        out[name] = text[
            m.end() : hits[i + 1].start() if i + 1 < len(hits) else len(text)
        ].strip()
    return out, duplicates


def diagnoses(text):
    sec, _ = sections(text)
    body = sec.get("Discharge Diagnosis", "")
    numbered = re.findall(r"(?ms)^\s*\d+[.)]\s*(.+?)(?=^\s*\d+[.)]\s|\Z)", body)
    values = numbered or [
        s.strip(" -*\t") for s in body.splitlines() if s.strip(" -*\t")
    ]
    return [
        re.sub(r"\s+", " ", s).strip()
        for s in values
        if s.strip().lower().rstrip(".")
        not in {
            "",
            "none",
            "not documented",
            "unknown",
            "n/a",
            "not available",
            "not specified",
        }
    ]


def scalar_text(task, note):
    if task != "surgery":
        return note["ehr"]
    note_sections, duplicates = sections(note["ehr"])
    targets = ("History of Present Illness", "Brief Hospital Course")
    if set(targets) & set(duplicates):
        raise ValueError("Duplicate surgical input section, case " + note["pmcid"])
    return "\n\n".join((f"{s}:\n" + note_sections.get(s, "")).rstrip() for s in targets)
