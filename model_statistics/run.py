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
    parser.add_argument("--mentions", action="store_true", help="Stratify by surgery and diagnosis mentions")
    parser.add_argument("--confirmed-operations", type=Path, help="Reviewed operation PMCID CSV")
    parser.add_argument("--sepsis-forecasts", type=Path, nargs="+",
                        help="Replace the entire archived sepsis arm with S3 forecasts")
    parser.add_argument("--sepsis-labels", type=Path, help="Apply standalone R.4 labels last")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Score strict forecasts without presentation recovery",
    )
    args = parser.parse_args()
    if not args.forecasts and not args.judges and not args.sepsis_forecasts:
        parser.error("Supply at least one forecast or judge run.")
    labels, ref = inputs.references(args.references)
    hpi_labels = (
        inputs.apply_hpi_labels(labels, args.hpi_labels) if args.hpi_labels else None
    )
    sepsis = (inputs.apply_hpi_labels(labels, args.sepsis_labels, sepsis_only=True)
              if args.sepsis_labels else None)
    forecasts, forecast_files = inputs.forecasts(args.forecasts, labels, args.strict)
    s3_files = []
    if args.sepsis_forecasts:
        revised, s3_files = inputs.forecasts(args.sepsis_forecasts, labels, args.strict)
        if not revised or any(key[0] != "sepsis" for key in revised):
            parser.error("--sepsis-forecasts requires a nonempty sepsis-only run.")
        forecasts = {k: v for k, v in forecasts.items() if k[0] != "sepsis"}
        forecasts.update(revised)
    judges, judge_files = inputs.judgments(args.judges, labels)
    results = [
        *report.forecast_statistics(labels, forecasts),
        *report.judge_statistics(labels, judges),
    ]
    if not results:
        parser.error("No group of forecasts or judgments was found.")
    if (args.mentions or args.confirmed_operations) and not args.admission_notes:
        parser.error("Admission cue analysis requires --admission-notes.")
    temporal = None
    if args.admission_notes:
        files = {str(path): sha(path) for path in args.admission_notes}
        flags = sensitivity.screen(args.admission_notes, labels)
        temporal = {"cases": len(labels), "flagged": len(flags), "input_hashes": files}
        for name, subset in (("flagged", flags), ("unflagged", labels.keys() - flags.keys())):
            results.extend(sensitivity.subgroup_statistics(labels, forecasts, subset, name))
        save(args.output_dir / "temporal_screen.json", {**temporal, "flags": flags})
        if args.mentions or args.confirmed_operations:
            from pipeline import mentions
            analysis = mentions.analyze(args.admission_notes, labels, forecasts, judges, args.confirmed_operations)
            if args.confirmed_operations:
                analysis["operations_sha256"] = sha(args.confirmed_operations)
            save(args.output_dir / "mentions.json", analysis)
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
            "sepsis_labels": sepsis,
            "sepsis_forecasts": s3_files,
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
