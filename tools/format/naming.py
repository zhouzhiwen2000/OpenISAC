"""Check identifiers reported on lines added relative to a Git revision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess

from source import source_files


def added_lines(base: str, path: Path) -> list[tuple[int, int]]:
    diff = subprocess.check_output(
        ["git", "diff", "--no-color", "--no-ext-diff", "--unified=0", base, "--", path]
    )
    ranges = []
    for start, count in re.findall(rb"^@@ -[0-9,]+ \+(\d+)(?:,(\d+))? @@", diff, re.MULTILINE):
        length = int(count or 1)
        if length:
            ranges.append((int(start), int(start) + length - 1))
    return ranges


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    args = parser.parse_args()
    failed = False
    for path in source_files(args.base):
        if path.suffix not in {".py", ".cpp", ".hpp", ".cc"}:
            continue
        ranges = added_lines(args.base, path)
        if not ranges:
            continue
        if path.suffix == ".py":
            # Ruff reports the entire module. Apply the same changed-line policy as clang-tidy.
            result = subprocess.run(
                [
                    "ruff",
                    "check",
                    "--select",
                    "N801,N802,N803",
                    "--output-format",
                    "json",
                    "--exit-zero",
                    path,
                ],
                stdout=subprocess.PIPE,
                check=True,
            )
            for diagnostic in json.loads(result.stdout):
                row = diagnostic["location"]["row"]
                if any(start <= row <= end for start, end in ranges):
                    print(f"{path}:{row}: {diagnostic['code']} {diagnostic['message']}")
                    failed = True
        else:
            if not (args.build_dir / "compile_commands.json").exists():
                parser.exit(2, f"Configure {args.build_dir} with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON first.\n")
            line_filter = json.dumps([{"name": str(path), "lines": ranges}])
            result = subprocess.run(
                [
                    "clang-tidy",
                    "-p",
                    args.build_dir,
                    "--quiet",
                    "--header-filter=.*",
                    f"--line-filter={line_filter}",
                    path,
                ]
            )
            failed |= result.returncode != 0
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
