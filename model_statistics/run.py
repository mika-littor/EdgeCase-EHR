"""Calculate the paper's benchmark statistics per model and reasoning setting."""

import argparse
from pathlib import Path
import sys

# The sibling projects define the frozen input schemas and shared scoring helpers.
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from pipeline import inputs, report, sensitivity
from zero_shot.pipeline.common import save, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--references",
        required=True,
        type=Path,
        help="Label bundle or reference CSV/JSONL",
    )
    parser.add_argument(
        "--forecasts",
        type=Path,
        nargs="+",
        default=[],
        help="Zero-shot runs or forecast exports",
    )
    parser.add_argument(
        "--judges",
        type=Path,
        nargs="+",
        default=[],
        help="Evaluated model judge run directories",
    )
    parser.add_argument(
        "--admission-notes",
        nargs="+",
        type=Path,
        help="Screen the full cohort for Appendix K.2",
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Compute Appendix K.1 intervals on the best supplied settings",
    )
    parser.add_argument(
        "--hpi-labels",
        type=Path,
        help="Revised PMCID-keyed sepsis and four organ references",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Score strict forecasts without presentation recovery",
    )
    args = parser.parse_args()
    if not args.forecasts and not args.judges:
        parser.error("Supply at least one forecast or judge run.")
    labels, ref = inputs.references(args.references)
    hpi_labels = (
        inputs.apply_hpi_labels(labels, args.hpi_labels) if args.hpi_labels else None
    )
    forecasts, forecast_files = inputs.forecasts(args.forecasts, labels, args.strict)
    judges, judge_files = inputs.judgments(args.judges, labels)
    results = [
        *report.forecast_statistics(labels, forecasts),
        *report.judge_statistics(labels, judges),
    ]
    if not results:
        parser.error("No group of forecasts or judgments was found.")
    temporal = None
    if args.admission_notes:
        files = {str(path): sha(path) for path in args.admission_notes}
        flags = sensitivity.screen(args.admission_notes, labels)
        temporal = {"cases": len(labels), "flagged": len(flags), "input_hashes": files}
        results.extend(sensitivity.unflagged_statistics(labels, forecasts, flags))
        save(args.output_dir / "temporal_screen.json", {**temporal, "flags": flags})
    if args.bootstrap:
        sensitivity.bootstrap(results, labels, forecasts, judges)
    results.sort(
        key=lambda row: tuple(
            row[k] for k in ("model", "effort", "task", "analysis", "population")
        )
    )
    report.write(
        args.output_dir,
        results,
        {
            "references": ref,
            "hpi_labels": hpi_labels,
            "temporal_screen": temporal,
            "bootstrap": {"seed": 20261205, "replicates": 50000}
            if args.bootstrap
            else None,
            "cohort_size": len(labels),
            "forecasts": forecast_files,
            "judges": judge_files,
            "format_recovery": not args.strict,
        },
    )
    print(
        f"Wrote {len(results)} statistics rows for {len({(r['model'], r['effort']) for r in results})} model settings."
    )


if __name__ == "__main__":
    main()
