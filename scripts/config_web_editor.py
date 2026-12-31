from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__:
    from .openisac_studio import config, isolation
else:
    from openisac_studio import config, isolation

# Keep the original script entry points for external editor helpers.
enabled_if_rule_satisfied_for_data = config.enabled_if_rule_satisfied_for_data
load_yaml_with_layout = config.load_yaml_with_layout
normalize_payload_data = config.normalize_payload_data
render_yaml = config.render_yaml
build_form_payload = config.build_form_payload
standardize_config_templates = config.standardize_config_templates
build_cpu_plan = isolation.build_cpu_plan
format_cpu_spec = isolation.format_cpu_list
all_logical_cpu_ids = isolation.all_cpu_ids


def configured_cpu_values(data: dict[str, Any], side: str = "bs") -> list[int]:
    return isolation.extract_critical_cores(data, side=side)


def command_backend(command: str) -> str:
    executable = Path(command.strip().split(maxsplit=1)[0]).name.upper() if command.strip() else ""
    return {"CUDABS": "cuda", "CUDAUE": "cuda"}.get(executable, "cpu")


def all_logical_cpu_spec() -> str:
    return format_cpu_spec(all_logical_cpu_ids())


@dataclass(frozen=True)
class TabConfig:
    yaml_path: Path
    sample_candidates: tuple[Path, ...]


class ConfigEditorApp:
    def __init__(self, repo_root: Path, build_dir: Path) -> None:
        self.repo_root = repo_root
        self.build_dir = build_dir
        self.tabs: dict[str, TabConfig] = {
            "bs": TabConfig(
                yaml_path=build_dir / "BS.yaml",
                sample_candidates=(
                    repo_root / "config" / "BS_X310.yaml",
                    repo_root / "config" / "BS_B210.yaml",
                ),
            ),
            "ue": TabConfig(
                yaml_path=build_dir / "UE.yaml",
                sample_candidates=(
                    repo_root / "config" / "UE_X310.yaml",
                    repo_root / "config" / "UE_B210.yaml",
                ),
            ),
        }

    def tab_config(self, name: str) -> TabConfig:
        try:
            return self.tabs[name]
        except KeyError as exc:
            raise RuntimeError(f"Unknown tab '{name}'.") from exc

    def load_config(self, name: str) -> dict[str, Any]:
        tab = self.tab_config(name)
        document = config.ConfigDocument.load(name, tab.yaml_path, tab.sample_candidates)
        mtime = (
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(tab.yaml_path.stat().st_mtime))
            if tab.yaml_path.exists()
            else None
        )
        return {
            "ok": True,
            "path": str(tab.yaml_path),
            "exists": tab.yaml_path.exists(),
            "source_path": str(document.source),
            "mtime": mtime,
            **document.form(),
        }

    def save_config(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        tab = self.tab_config(name)
        draft = config.ConfigDocument.load(name, tab.yaml_path, tab.sample_candidates).preview(payload)
        draft.save()
        warnings = draft.warnings
        result = self.load_config(name)
        if warnings:
            result["warnings"] = warnings
            result["warning"] = warnings[0]
        return result

    def _load_tab_data(self, name: str) -> dict[str, Any]:
        tab = self.tab_config(name)
        return config.ConfigDocument.load(name, tab.yaml_path, tab.sample_candidates).sections

    def preview_cpu_plan(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        tab = self.tab_config(name)
        draft = config.ConfigDocument.load(name, tab.yaml_path, tab.sample_candidates).preview(payload)
        command = payload.get("command", "")
        if not isinstance(command, str):
            raise RuntimeError("Command must be a string.")
        backend = payload.get("backend", command_backend(command))
        override = payload.get("isolate_cpu_spec", "")
        if not isinstance(override, str) or not isinstance(backend, str):
            raise RuntimeError("backend and isolate_cpu_spec must be strings.")
        enabled, both = payload.get("isolate_cpu", True), payload.get("isolate_both", False)
        if not isinstance(enabled, bool) or not isinstance(both, bool):
            raise RuntimeError("isolate_cpu and isolate_both must be booleans.")
        return self.cpu_plan_for_tab(
            name,
            data=draft.sections,
            backend=backend,
            isolate_enabled=enabled,
            isolate_both=both,
            override_isolate_spec=override,
        )

    def cpu_plan_for_tab(
        self,
        name: str,
        *,
        isolate_enabled: bool = True,
        override_isolate_spec: str | None = None,
        isolate_both: bool = False,
        data: dict[str, Any] | None = None,
        backend: str = "cpu",
    ) -> dict[str, Any]:
        self.tab_config(name)
        cfg = data if data is not None else self._load_tab_data(name)
        other = "ue" if name == "bs" else "bs"
        peer = self._load_tab_data(other) if isolate_both else None
        plan = build_cpu_plan(
            cfg,
            side=name,
            backend=backend,
            peer_data=peer,
            isolate_enabled=isolate_enabled,
            override_isolate_spec=override_isolate_spec,
        )
        return {"ok": True, "tab": name, **plan}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenISAC Studio configuration, tuning and runtime service.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host, e.g. 0.0.0.0 for remote access.")
    parser.add_argument("--port", type=int, default=8765, help="HTTP listen port.")
    parser.add_argument(
        "--build-dir",
        default="build",
        help="Working directory for BS.yaml and UE.yaml (default: build).",
    )
    parser.add_argument(
        "--program-dir",
        type=Path,
        help="Optional directory for executables only. Defaults to the working directory.",
    )
    parser.add_argument(
        "--standardize-configs",
        action="store_true",
        help="Rewrite config/*.yaml templates using the editor schema order, then exit.",
    )
    parser.add_argument("--no-auto-tuning", action="store_true", help="Skip automatic systemd setup.")
    parser.add_argument("--cert", help="PEM server certificate chain")
    parser.add_argument("--key", help="PEM private key")
    parser.add_argument("--password-file", type=Path, help="Mode 0600 file containing a login secret")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    if args.standardize_configs:
        rewritten = standardize_config_templates(repo_root)
        for path in rewritten:
            print(f"standardized {path.relative_to(repo_root)}")
        return 0

    build_dir = (repo_root / args.build_dir).resolve()
    app = ConfigEditorApp(repo_root=repo_root, build_dir=build_dir)
    import uvicorn

    if __package__:
        from .openisac_studio.web import create_app
    else:
        from openisac_studio.web import create_app
    remote = args.host not in {"127.0.0.1", "localhost", "::1"}
    if remote or any([args.cert, args.key, args.password_file]):
        if not all([args.cert, args.key, args.password_file]):
            raise SystemExit("HTTPS requires --cert, --key and --password-file.")
        if args.password_file.stat().st_mode & 0o077:
            raise SystemExit("Restrict the password file to its owner (chmod 600).")
        secret = args.password_file.read_text().rstrip("\r\n")
        if not secret:
            raise SystemExit("Empty password file.")
    else:
        secret = None
    if not args.no_auto_tuning:
        if __package__:
            from .openisac_studio import service
        else:
            from openisac_studio import service
        if not service.ensure():
            print("Studio system tuning is in preview mode.")
    uvicorn.run(
        create_app(
            app,
            secret=secret,
            program_dir=(repo_root / args.program_dir).resolve() if args.program_dir else None,
        ),
        host=args.host,
        port=args.port,
        ssl_certfile=args.cert,
        ssl_keyfile=args.key,
        proxy_headers=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
