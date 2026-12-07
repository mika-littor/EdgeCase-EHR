"""Project saved twelve-section notes to the revised eleven-section schema."""

import argparse
from pathlib import Path

import sys

# Support both the standalone CLI and the cohort coordinator.
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from ehr_creation.pipeline.common import rows, text_sha, write_rows
from ehr_creation.pipeline.filters import (
    EXTENSION_HEADERS,
    PARENT_HEADERS,
    PROCEDURE_HEADER,
    section_headers,
)


def project(text):
    lines = text.splitlines(keepends=True)
    headings = list(section_headers(lines, PARENT_HEADERS))
    names = tuple(name for _, name in headings)
    if names == EXTENSION_HEADERS:
        return text
    if names != PARENT_HEADERS:
        raise ValueError(
            "A note must have the parent or extension headers exactly once in order."
        )
    index = names.index(PROCEDURE_HEADER)
    start, next_section = headings[index][0], headings[index + 1][0]
    return "".join(lines[:start] + lines[next_section:])


def projected_records(records, field):
    for record in records:
        note = record.get(field)
        if not isinstance(note, str) or not note.strip():
            raise ValueError(
                f"{record.get('pmcid', 'Unknown PMCID')} has no text in {field}."
            )
        try:
            projected = project(note)
            updated = {**record, field: projected}
            digest_field = {
                "generated_ehr_after_correction": "corrected_ehr_sha256",
                "generated_ehr": "ehr_sha256",
                "ehr": "ehr_sha256",
            }.get(field)
            if digest_field:
                if record.get(digest_field) and record[digest_field] != text_sha(note):
                    raise ValueError("Input note hash disagrees with its text.")
                updated[digest_field] = text_sha(projected)
            yield updated
        except ValueError as error:
            raise ValueError(
                f"{record.get('pmcid', 'Unknown PMCID')}: {error}"
            ) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--field", default="generated_ehr")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("--input must be an existing JSONL file")
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must be a separate file")
    write_rows(args.output, projected_records(rows(args.input), args.field))


if __name__ == "__main__":
    main()
