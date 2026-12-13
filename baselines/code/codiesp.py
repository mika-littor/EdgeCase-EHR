"""Test retrospective span retrieval on the English CodiEsp test documents."""

import argparse
from collections import defaultdict
import csv
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile

from span_icd import CHECKPOINT_REVISION, digest, link_notes


def load_test(path):
    with ZipFile(path) as archive:
        files = archive.namelist()
        [reference] = [name for name in files if name.endswith("/test/testD.tsv")]
        associations = csv.reader(StringIO(archive.read(reference).decode("utf-8-sig")), delimiter="\t")
        labels = defaultdict(set)
        for case_id, code in associations:
            if not code.strip():
                raise ValueError("The test labels include a blank code.")
            labels[case_id].add(code.strip().upper()[:3])
        cohort = []
        for name in sorted(files):
            if "/test/text_files_en/" not in name or not name.endswith(".txt"):
                continue
            case_id = Path(name).stem
            content = archive.read(name).decode("utf-8-sig")
            cohort.append({"pmcid": case_id, "admission_note": content})
        ids = {row["pmcid"] for row in cohort}
        if not ids or len(cohort) != len(ids) or labels.keys() - ids:
            raise ValueError("Expected distinct test documents covering the label roster.")
    return cohort, [labels[row["pmcid"]] for row in cohort]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cohort, labels = load_test(args.archive)
    descriptions = json.loads(args.catalog.read_bytes())
    metrics = link_notes(cohort, descriptions, labels, args.model)
    metrics.update(
        codiesp_sha256=digest(args.archive),
        catalog_sha256=digest(args.catalog),
        checkpoint=CHECKPOINT_REVISION,
        missing_gold_assignments=sum(len(codes - descriptions.keys()) for codes in labels),
        gold_assignments=sum(map(len, labels)),
    )
    args.output.write_text(json.dumps(metrics, separators=(",", ":")) + "\n", encoding="utf-8")
    print(metrics["scores"], flush=True)
