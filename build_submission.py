"""Build a source-only ZIP for anonymous review."""

import argparse
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
STAGES = (
    "download_and_filtration",
    "ehr_creation",
    "error_pipeline",
    "task_labeling",
    "conclusion_labeling",
    "zero_shot",
    "judges",
    "model_statistics",
    "external_validation",
    "baselines",
    "fine_tuning",
    "error_analysis",
)
ROOT_FILES = (
    ".gitattributes",
    ".gitignore",
    "README.md",
    "TERMS.md",
    "requirements.txt",
    "build_submission.py",
    "verify_artifact.py",
    "run_ehr.py",
    "prepare_cohort.py",
)
STAGE_FILES = (
    ".gitignore",
    "README.md",
    "requirements.txt",
    "run.py",
    "project_schema.py",
    "build_index.py",
    "articles.py",
    "SDBENCH_LICENSE.txt",
)
SOURCE_DIRS = ("code", "pipeline", "source_snapshot", "configs", "prompts")
SOURCE_SUFFIXES = {".py", ".json", ".txt", ".yaml", ".yml"}
PRIVATE = re.compile(
    r"(?i)(?:[a-z]:[\\/]users[\\/]|/(?:home|cs/labs)/[^\s/]+|"
    r"\b(?:sk-(?:proj-)?|sk-ant-)[A-Za-z0-9_-]{24,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)


def source_files():
    """Only package the reviewed paths in the distribution manifest."""
    paths = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([^\\:]+)", line)
        if not match:
            raise ValueError("Malformed SHA256SUMS entry.")
        name = match[2]
        relative = PurePosixPath(name)
        if relative.is_absolute() or relative.as_posix() != name or ".." in relative.parts:
            raise ValueError(f"Invalid distribution path: {name}")
        parts = relative.parts
        stage_file = len(parts) == 2 and parts[0] in STAGES and parts[1] in STAGE_FILES
        stage_source = (len(parts) >= 3 and parts[0] in STAGES and parts[1] in SOURCE_DIRS
                        and relative.suffix in SOURCE_SUFFIXES)
        if name not in ROOT_FILES and not stage_file and not stage_source:
            raise ValueError(f"Unexpected distribution file: {name}")
        path = ROOT / relative
        if path in paths or not path.is_file():
            raise ValueError(f"Duplicate or missing distribution file: {name}")
        paths[path] = match[1]
    if not all(ROOT / name in paths for name in ROOT_FILES):
        raise ValueError("The distribution manifest omits a required root file.")
    return sorted(paths.items())


def write_entry(archive, name, data):
    info = ZipInfo(name)
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED)


def build(output):
    files = {}
    for path, expected in source_files():
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError("A package source points outside the software tree.")
        name = path.relative_to(ROOT).as_posix()
        data = path.read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Source has changed since the manifest was recorded: {name}.")
        if path.name != Path(__file__).name and PRIVATE.search(
            data.decode("utf-8-sig")
        ):
            raise ValueError(f"Review path or credential-like content in {name}.")
        if path.suffix == ".py":
            compile(data, name, "exec")
        files[name] = data
    manifest = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w") as archive:
        for name, data in sorted(files.items()):
            write_entry(archive, name, data)
        write_entry(archive, "SHA256SUMS", manifest.encode())
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP did not pass its integrity check.")
    temporary.replace(output)
    print(f"Wrote {output.name} with {len(files)} source files and SHA256SUMS.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".zip":
        parser.error("Use a .zip filename.")
    build(args.output.resolve())


if __name__ == "__main__":
    main()
