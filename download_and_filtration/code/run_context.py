"""Resolve the output root supplied by the public run.py entry point."""

import json
import os
from pathlib import Path


run_dir = os.environ.get('ACL_FILTRATION_RUN_DIR')
if not run_dir:
    raise SystemExit('Start this stage with run.py in the project directory.')
ROOT = Path(run_dir).resolve()
CONFIG = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
