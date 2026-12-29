"""Select the stream and processing mode before importing Qt."""

from __future__ import annotations

import argparse
import os


def main(mode: str, argv=None, *, backend: bool = False) -> int:
    if backend:
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--mode", choices=("auto", "mono", "bi"), default="auto")
        options, rest = parser.parse_known_args(argv)
        if options.mode != "auto":
            mode = options.mode
        argv = ["--backend", *rest]
    if mode not in {"mono", "bi"}:
        raise ValueError(f"Unsupported sensing viewer mode: {mode}")
    os.environ["OPENISAC_FAST_VIEWER_MODE"] = mode
    try:
        from . import fast_viewer
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Missing Python dependency: {exc.name}. Install requirements.txt.") from exc
    return int(fast_viewer.run_app(argv))
