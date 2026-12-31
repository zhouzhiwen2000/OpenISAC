"""Provision the host tuning socket on local Studio startup, never from an HTTP request."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

NAME = "openisac-studio-tuning"
UNITS = Path("/etc/systemd/system")
PROGRAM = Path("/usr/local/libexec/openisac-studio/executor.py")
SOURCE = Path(__file__).with_name("executor.py")
SYSTEMCTL = "/usr/bin/systemctl"
MARKER = "# Managed by OpenISAC Studio"


def unit_files(uid: int) -> dict[Path, str]:
    if uid <= 0:
        raise ValueError("Studio requires a non-root account")
    return {
        UNITS / f"{NAME}.socket": f"""{MARKER}
[Unit]
Description=OpenISAC Studio local tuning socket

[Socket]
ListenStream=/run/openisac-studio/control.sock
SocketUser={uid}
SocketMode=0600
DirectoryMode=0711
RemoveOnStop=yes

[Install]
WantedBy=sockets.target
""",
        UNITS / f"{NAME}.service": f"""{MARKER}
[Unit]
Description=OpenISAC Studio tuning executor
Requires={NAME}.socket
After={NAME}.socket

[Service]
Type=exec
ExecStart=/usr/bin/python3 -I -S {PROGRAM} --uid {uid} --systemd
WorkingDirectory=/
UMask=0077
NoNewPrivileges=yes
Restart=on-failure
RestartSec=2
""",
    }


# Only migrate the original Studio release. Leave custom executors untouched.
LEGACY = "91a2cd2de8eb68cb14a4274aa8079b8c8c0285d4e8390955a829249e5dcc33f1"


def legacy_executor():
    return PROGRAM.is_file() and hashlib.sha256(PROGRAM.read_bytes()).hexdigest() == LEGACY


def write_once(path: Path, content: bytes, *, upgrade=False) -> None:
    if path.is_symlink() or (path.exists() and not upgrade and path.read_bytes() != content):
        raise ValueError(f"Existing installation differs at {path}")
    if path.exists():
        info = path.stat()
        if info.st_uid or info.st_mode & 0o022:
            raise ValueError(f"Unsafe service file: {path}")
        if not upgrade:
            return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
    try:
        os.chmod(f.name, 0o644)
        if upgrade:
            os.replace(f.name, path)
        else:
            os.link(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def install(uid: int) -> None:
    """Install fixed units and a root-owned snapshot, without running code from the checkout at boot."""
    files = unit_files(uid)
    PROGRAM.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    for directory in (PROGRAM.parent, UNITS):
        info = directory.stat()
        if directory.is_symlink() or info.st_uid or info.st_mode & 0o022:
            raise ValueError(f"Unsafe service directory: {directory}")
    upgrade = legacy_executor()
    for path, text in files.items():
        write_once(path, text.encode())
    write_once(PROGRAM, SOURCE.read_bytes(), upgrade=upgrade)
    for args in (["daemon-reload"], ["enable", "--now", NAME + ".socket"]):
        subprocess.run([SYSTEMCTL, *args], check=True, timeout=30)

    if upgrade:
        subprocess.run([SYSTEMCTL, "try-restart", NAME + ".service"], check=True, timeout=30)


def authorize() -> bool:
    # Interactive authorization belongs to the launching user, not a browser client.
    command = ["/usr/bin/python3", "-I", "-S", str(Path(__file__).resolve())]
    sudo = Path("/usr/bin/sudo")
    if sudo.exists():
        if subprocess.run([str(sudo), "-n", *command], stderr=subprocess.DEVNULL, timeout=65).returncode == 0:
            return True
        if sys.stdin.isatty():
            return subprocess.run([str(sudo), *command]).returncode == 0
    if (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")) and Path("/usr/bin/pkexec").exists():
        return subprocess.run(["/usr/bin/pkexec", *command]).returncode == 0
    return False


def ensure() -> bool:
    from . import executor

    try:
        status = executor.call({"action": "status"}, timeout=3)
        if "defaults" in status or not legacy_executor():
            return status.get("ok", True)
    except (FileNotFoundError, ConnectionRefusedError):
        pass
    except (OSError, ValueError):
        return False
    if not os.getuid() or not Path("/run/systemd/system").is_dir() or not Path(SYSTEMCTL).exists():
        return False
    try:
        print("OpenISAC Studio: setting up local system tuning with systemd.", file=sys.stderr)
        if authorize():
            return executor.call({"action": "status"}, timeout=5).get("ok", True)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Studio tuning setup: {exc}", file=sys.stderr)
    return False


if __name__ == "__main__":
    if os.geteuid() != 0:
        raise SystemExit("Studio tuning installation requires local administrator authorization")
    install(int(os.getenv("SUDO_UID") or os.environ["PKEXEC_UID"]))
