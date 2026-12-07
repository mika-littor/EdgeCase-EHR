"""Build or inspect the local terminology index used for ICD reference labeling."""

import argparse
import json
from pathlib import Path

from pipeline.index import build_index, search_candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--database", type=Path, required=True)
    build.add_argument("--descriptions", type=Path, required=True)
    build.add_argument("--map", dest="map_path", type=Path, required=True)
    build.add_argument("--icd-codes", type=Path, required=True)
    search = subparsers.add_parser("search")
    search.add_argument("--database", type=Path, required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if args.action == "build":
        output = build_index(
            args.database, args.descriptions, args.map_path, args.icd_codes, force=False
        )
    else:
        output = search_candidates(args.database, args.query, limit=args.limit)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
