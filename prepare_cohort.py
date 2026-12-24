"""Prepare the downloaded EdgeCase-EHR cohort for the benchmark, or print one case."""

import argparse
import gzip
import json
import os
from pathlib import Path
import sys
import zlib

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "runs/data/cohort"
COHORT = ROOT / "cohort.jsonl"
RELEASES = {31: 4831, 11: 1722}  # number of compressed files: number of encounters


def read_part(path, icd_category):
    """Yield the encounters in one compressed file with the field names that the tasks use."""
    number = 0
    try:
        with gzip.open(path, "rt", encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                row = json.loads(line)
                row["pmcid"] = row.pop("case_report_pmcid")
                row["statements"] = row["report_conclusions"]["statements"]
                row["icd_10_cm_categories"] = sorted(
                    {icd_category(code) for code in row["icd_10_cm_codes"]}
                )
                yield row
    except (OSError, EOFError, zlib.error) as error:
        raise ValueError(f"Cannot read {path}: {error}. Download it again.") from error
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{path.name}, line {number}: {type(error).__name__}: {error}") from error


def prepare(data, output):
    """Join the compressed files into the JSONL file that the task commands read."""
    from task_labeling.pipeline.dataset import icd_category

    if output.exists():
        raise ValueError(f"{output} already exists. Move or delete it to prepare the cohort again.")
    parts = sorted(path for path in data.glob("*.jsonl.gz") if not path.name.startswith("."))
    expected = RELEASES.get(len(parts))
    if expected is None:
        raise ValueError(
            f"Found {len(parts)} compressed files in {data}. "
            "Download all files from one dataset, and only that dataset, into this folder."
        )
    records = [row for part in parts for row in read_part(part, icd_category)]
    distinct = len({row["pmcid"] for row in records})
    if len(records) != expected or distinct != expected:
        raise ValueError(
            f"Expected {expected:,} encounters and read {len(records):,} rows with "
            f"{distinct:,} different PMCIDs. Check the download for missing or repeated files."
        )
    with output.open("x", encoding="utf-8", newline="\n") as target:
        try:
            for row in records:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
        except BaseException:
            target.close()
            output.unlink()
            raise
    print(f"Wrote {len(records):,} encounters to {output.name}")


def find(cohort, pmcid):
    if not cohort.is_file():
        raise ValueError(f"{cohort} does not exist. Run python prepare_cohort.py first.")
    wanted = pmcid.strip().upper()
    if not wanted.startswith("PMC"):
        wanted = "PMC" + wanted
    with cohort.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["pmcid"] == wanted:
                return row
    raise ValueError(f"{wanted} is not in {cohort.name}.")


def show(row):
    """Print the note, the labels and other fields, and the authors' insights for one encounter."""
    print(f"{row['pmcid']}\n\nNOTE\n\n{row['ehr'].strip()}\n\nLABELS AND OTHER FIELDS\n")
    printed = ("pmcid", "ehr", "statements", "report_conclusions")
    for name, value in row.items():
        if name not in printed and not name.endswith("sha256"):
            print(f"{name}: {json.dumps(value, ensure_ascii=False)}")
    print("\nAUTHORS' INSIGHTS\n")
    for number, statement in enumerate(row["statements"], 1):
        text = statement if isinstance(statement, str) else json.dumps(statement, ensure_ascii=False)
        print(f"{number}. {text}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Folder with the downloaded .jsonl.gz files")
    parser.add_argument("--cohort", type=Path, default=COHORT, help="Prepared JSONL file to write, or to read with --show")
    parser.add_argument("--show", metavar="PMCID", help="Print one encounter from the prepared file, such as PMC13380491")
    args = parser.parse_args()
    try:
        if args.show is not None:
            sys.stdout.reconfigure(encoding="utf-8")
            show(find(args.cohort, args.show))
            sys.stdout.flush()
        else:
            prepare(args.data, args.cohort)
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
