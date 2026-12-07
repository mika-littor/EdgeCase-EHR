"""Recognize the production EHR section names and aliases."""

import re

ALIASES = {
    "PRESENT ILLNESS": "HISTORY OF PRESENT ILLNESS",
    "HOSPITAL COURSE": "BRIEF HOSPITAL COURSE",
    "MEDICATIONS PRIOR TO ADMISSION": "MEDICATIONS ON ADMISSION",
    "PHYSICAL EXAM": "PHYSICAL EXAMINATION",
    "DISCHARGE DIAGNOSIS": "HOSPITALIZATION DIAGNOSES",
    "DISCHARGE DIAGNOSES": "HOSPITALIZATION DIAGNOSES",
}


def normalize(section):
    section = re.sub(r"\s+", " ", section.strip().strip("[]").rstrip(":").upper())
    return ALIASES.get(section, section)


def section_spans(ehr):
    # Recognize known EHR headers in any case, bracketed or inline, without
    # treating arbitrary subheadings as top-level sections.
    known = (
        set(ALIASES)
        | set(ALIASES.values())
        | {
            "ALLERGIES",
            "CHIEF COMPLAINT",
            "PAST MEDICAL HISTORY",
            "PAST SURGICAL HISTORY",
            "SOCIAL HISTORY",
            "FAMILY HISTORY",
            "MAJOR SURGICAL OR INVASIVE PROCEDURE",
            "MAJOR SURGICAL/INVASIVE PROCEDURE",
            "PERTINENT RESULTS",
            "ANCHOR EVENT",
            "SELECTED ENCOUNTER",
            "ENCOUNTER BOUNDARY",
        }
    )
    matches = []
    for match in re.finditer(
        r"(?m)^[ \t]*(?:\*\*)?\[?([A-Za-z][A-Za-z /,()\-]+)\]?[ \t]*:(?:\*\*)?[ \t]*",
        ehr,
    ):
        label = re.sub(r"\s+", " ", match.group(1).strip().upper())
        if label in known:
            matches.append((normalize(label), match.start(), match.end()))
    return [
        (label, start, end, matches[i + 1][1] if i + 1 < len(matches) else len(ehr))
        for i, (label, start, end) in enumerate(matches)
    ]
