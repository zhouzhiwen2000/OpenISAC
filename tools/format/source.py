"""Format maintained Git files, or check the working tree against a base revision."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {"docs", "measurement", "output"}
# The shared-memory ABI header is copied from the W1700K host service.
SKIP_FILES = {"include/xr1710g/w1700k_stream.h"}


def source_files(base: str | None) -> list[Path]:
    args = ["diff", "--name-only", "--diff-filter=ACMRT", "-z", base, "--"] if base else ["ls-files", "-z"]
    names = subprocess.check_output(["git", *args]).split(b"\0")
    paths = [Path(os.fsdecode(name)) for name in names if name]
    return [
        p
        for p in paths
        if p.parts[0] not in SKIP_DIRS
        and str(p) not in SKIP_FILES
        and not p.name.endswith("-lock.json")
        and p.is_file()
        and not p.is_symlink()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("write", "check"))
    parser.add_argument("--base", help="Compare the current tracked files with this Git revision.")
    args = parser.parse_args()
    os.chdir(ROOT)
    write = args.mode == "write"
    files = source_files(args.base)
    failed = False

    def run(command: list[str], selected: list[Path]) -> None:
        nonlocal failed
        if selected:
            print(f"{command[0]} ({len(selected)} files)", flush=True)
            result = subprocess.run([*command, *selected], check=False)
            failed |= result.returncode != 0

    def select(*extensions: str) -> list[Path]:
        return [p for p in files if p.suffix in extensions]

    run(
        ["clang-format", *(["-i"] if write else ["--dry-run", "--Werror"])],
        select(".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".cuh", ".hip"),
    )
    python = select(".py")
    run(["ruff", "format", *([] if write else ["--check"])], python)
    run(["ruff", "check", "--select", "F"], python)
    shell = [p for p in files if p.suffix in {".sh", ".bash"}]
    run(["shfmt", "-i", "4", "-ci", "-w" if write else "-d"], shell)
    run(["shellcheck", "-S", "error"], shell)
    run(
        ["tools/format/node_modules/.bin/prettier", "--write" if write else "--check"],
        select(".js", ".mjs", ".ts", ".json", ".css", ".astro", ".html"),
    )
    run(
        ["cmake-format", "-i" if write else "--check"],
        [p for p in files if p.name == "CMakeLists.txt" or p.suffix == ".cmake"],
    )
    run(["mh_style", "--single", "--input-encoding", "utf-8", *(["--fix"] if write else [])], select(".m"))
    run(["yamllint", "--strict"], select(".yml", ".yaml"))
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing. Run make format-install first.")
