"""Run the PMC acquisition and eligibility stages in a separate output directory."""

import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


PROJECT = Path(__file__).resolve().parent
COHORTS = ('parent', 'extension')
RECOVERY = {
    'check-downloads': 'check_public_xml_integrity.py',
    'refresh-download-metadata': 'refresh_failed_download_metadata.py',
    'recover-downloads': 'recover_public_xml_object_checksums.py',
}


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run_assets(config):
    return (
        Path('prompts') / f"{config['version_id']}.txt",
        Path('source_snapshot/filter_metadata.py'),
        Path('source_snapshot/combine_filtered_cases.py'),
    )


def initialize(run_dir, cohort, pilot_cache, window=None):
    config = load_json(PROJECT / 'configs' / f'{cohort}.json')
    config['cohort'] = cohort
    if window is not None:
        config['start_date'], config['end_date'] = (value.isoformat() for value in window)
    if pilot_cache:
        config['pilot_cache'] = str(pilot_cache)
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = run_dir / 'setup.lock'
    with lock.open('x', encoding='utf-8') as handle:
        handle.write(str(os.getpid()))
    try:
        config_path = run_dir / 'config.json'
        if config_path.exists():
            return
        source_hashes = {}
        for relative in run_assets(config):
            destination = run_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            source = PROJECT / relative
            if destination.exists() and destination.read_bytes() != source.read_bytes():
                raise ValueError(f'Output directory already contains a different {relative}')
            shutil.copyfile(source, destination)
            source_hashes[relative.as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
        (run_dir / 'setup_verification.json').write_text(
            json.dumps({'source_hashes': source_hashes}, indent=2) + '\n', encoding='utf-8'
        )
        temporary = config_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
        temporary.replace(config_path)
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('download', 'prepare', 'filter', *RECOVERY))
    parser.add_argument('--run-dir', required=True, type=Path, help='Output directory for one cohort')
    parser.add_argument('--cohort', choices=COHORTS, help='Required when starting a new download')
    parser.add_argument('--start-date', type=date.fromisoformat, help='Override the first publication day (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=date.fromisoformat, help='Override the last publication day (YYYY-MM-DD)')
    parser.add_argument('--pilot-cache', type=Path, help='Optional read-only pilot run root containing data/')
    parser.add_argument('--key-file', type=Path, help='Optional OpenAI key file for filter (or use OPENAI_API_KEY)')
    parser.add_argument('--once', action='store_true', help='Process one streaming pass and exit')
    args = parser.parse_args()

    if args.phase != 'filter' and (args.key_file or args.once):
        parser.error('--key-file and --once apply to filter')
    if args.phase != 'download' and args.pilot_cache:
        parser.error('--pilot-cache applies to download')
    window = None
    if args.start_date is not None or args.end_date is not None:
        if args.phase != 'download' or not (args.start_date and args.end_date):
            parser.error('Provide --start-date and --end-date together on download.')
        if args.start_date > args.end_date:
            parser.error('--start-date must be on or before --end-date.')
        window = (args.start_date, args.end_date)
    run_dir = args.run_dir.resolve()
    if (run_dir == PROJECT or run_dir in PROJECT.parents
            or (PROJECT in run_dir.parents and PROJECT / 'runs' not in run_dir.parents)):
        parser.error('--run-dir must be outside the project or a subdirectory of runs/')
    pilot_cache = args.pilot_cache.resolve() if args.pilot_cache else None
    if pilot_cache and (pilot_cache == run_dir or not (pilot_cache / 'data').is_dir()):
        parser.error('--pilot-cache must be a separate run directory with a data/ folder')
    config_path = run_dir / 'config.json'
    if not config_path.exists():
        if args.phase != 'download' or not args.cohort:
            parser.error('Start a new run with download and --cohort parent or --cohort extension')
        try:
            initialize(run_dir, args.cohort, pilot_cache, window)
        except FileExistsError:
            parser.error('A setup lock exists. Check whether run setup is still active.')
        except ValueError as exc:
            parser.error(str(exc))
    config = load_json(config_path)
    if config.get('cohort') not in COHORTS:
        parser.error('--run-dir must refer to a run initialized by this project')
    if args.cohort and config['cohort'] != args.cohort:
        parser.error('This run directory is already initialized for a different cohort')
    if window and tuple(config[field] for field in ('start_date', 'end_date')) != tuple(
        value.isoformat() for value in window
    ):
        parser.error('This run directory already has a different publication window.')
    if pilot_cache and config.get('pilot_cache') != str(pilot_cache):
        parser.error('This run directory is already initialized with a different pilot cache setting')
    for relative in run_assets(config):
        path = run_dir / relative
        if not path.is_file() or path.read_bytes() != (PROJECT / relative).read_bytes():
            parser.error(f'Run asset differs from the frozen project source: {relative}')

    if args.phase == 'filter':
        command = ['streaming_filter.py']
        if args.key_file:
            command.extend(['--key-file', str(args.key_file.resolve())])
        if args.once:
            command.append('--once')
    elif args.phase in RECOVERY:
        command = [RECOVERY[args.phase]]
    else:
        command = ['run_full_filtration.py', args.phase]

    environment = dict(os.environ, ACL_FILTRATION_RUN_DIR=str(run_dir))
    executable = PROJECT / 'code' / command[0]
    invocation = [sys.executable, str(executable), *command[1:]]
    if args.phase not in RECOVERY:
        return subprocess.call(invocation, env=environment)

    lock = run_dir / 'running.lock'
    try:
        handle = lock.open('x', encoding='utf-8')
    except FileExistsError:
        parser.error('A download or recovery worker owns the run lock')
    try:
        with handle:
            handle.write(str(os.getpid()))
        return subprocess.call(invocation, env=environment)
    finally:
        lock.unlink()


if __name__ == '__main__':
    sys.exit(main())
