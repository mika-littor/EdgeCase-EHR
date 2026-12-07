import csv
import os
from pathlib import Path

HOSP = Path(os.getenv("MIMIC_HOSP_DIR", "hosp"))
DISCHARGE = Path(os.getenv("MIMIC_DISCHARGE_CSV", "note/discharge.csv"))
PROMPTS = Path(__file__).resolve().parents[2] / "task_labeling/prompts"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def phenotypes(codes):
    def prefixes(*prefix):
        return any(c.startswith(prefix) for c in codes)

    sepsis = {
        "A021",
        "A227",
        "A267",
        "A327",
        "A427",
        "A5486",
        "B377",
        "O0337",
        "O0387",
        "O0487",
        "O0737",
        "O0882",
        "O85",
        "O8604",
        "T8144XA",
        "T8112XA",
    }
    return {
        "sepsis": int(prefixes("A40", "A41", "R652", "P36") or bool(codes & sepsis)),
        "aki": int(prefixes("N17")),
        "ahf": int(
            bool(
                codes
                & {
                    "I5021",
                    "I5023",
                    "I5031",
                    "I5033",
                    "I5041",
                    "I5043",
                    "I50811",
                    "I50813",
                }
            )
        ),
        "ali": int("J80" in codes),
        "alf": int(prefixes("K720") or "K9182" in codes),
    }
