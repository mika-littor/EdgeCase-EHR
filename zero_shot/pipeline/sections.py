"""Parse the original EHR section headers."""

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
