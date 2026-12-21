"""Error analysis of benchmark forecasts. Run `python error_analysis/run.py` for the commands."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "code"), str(HERE.parent / "fine_tuning" / "code"), str(HERE.parent)]

COMMANDS = {
    "outcomes": ("outcomes", "error statistics per outcome for several forecast sets, with paired overlaps"),
    "typing": ("error_types", "LLM error typing of diagnosis and ICD errors for two sets: prepare, send (paid), report"),
    "blinded": ("blinded", "blinded sample of errors only one of two settings made, and a count of reviewers' labels"),
    "mechanics": ("mechanics", "finish reasons, token caps, unusable answers and where two settings disagree"),
}


def usage():
    print("usage: run.py COMMAND [options]\n\ncommands:")
    for name, (_, text) in COMMANDS.items():
        print(f"  {name:10s}  {text}")
    print("\nRun `python error_analysis/run.py COMMAND --help` for the options of a command.")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        usage()
        raise SystemExit(0 if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") else 2)
    module = __import__(COMMANDS[sys.argv[1]][0])
    module.main(sys.argv[2:])


if __name__ == "__main__":
    main()
