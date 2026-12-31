"""Single local status stream per BS/UE. Sockets belong to the sampler thread."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

try:
    import zmq
except ImportError:
    zmq = None

MODULES = (
    "radio_tx",
    "radio_rx",
    "udp_input",
    "udp_output",
    "ldpc_encode",
    "ldpc_decode",
    "ofdm_mod",
    "ofdm_demod",
    "sync",
    "reference",
    "sensing_rx",
    "sensing",
    "rd",
    "recording",
    "ertm",
    "measurement",
)
PROGRAMS = {"cpu": "", "cuda": "CUDA"}
_PROGRAM_NAMES = {
    prefix + side.upper(): (side, backend) for backend, prefix in PROGRAMS.items() for side in ("bs", "ue")
}
_PREFIX = f"@openisac.studio.v1.{os.geteuid()}."
_TOPIC = b"status "


def discover(build: Path) -> dict[str, tuple[int, str]]:
    """Find manual launches in this working directory, without taking ownership."""
    result = {}
    try:
        lines = Path("/proc/net/unix").read_text(errors="replace").splitlines()
    except OSError:
        return result
    for line in lines:
        if _PREFIX not in line:
            continue
        parts = line.split()
        if len(parts) != 8 or parts[3] != "00010000" or not parts[7].startswith(_PREFIX):
            continue
        try:
            pid = int(parts[7][len(_PREFIX) :])
            proc = Path("/proc") / str(pid)
            if proc.stat().st_uid != os.geteuid() or not (proc / "cwd").samefile(build):
                continue
            side, backend = _PROGRAM_NAMES[(proc / "exe").readlink().name]
            result.setdefault(side, (pid, backend))
        except (OSError, ValueError, KeyError):
            continue
    return result


class Subscriber:
    """Subscribe to state and optional performance topics, never to IQ data."""

    def __init__(self, side: str, pid: int):
        self.side = side
        self.pid = pid
        self.socket = None
        self.subscribed = set()
        self.packet = None
        self.updated = 0.0

    def close(self):
        if self.socket is not None:
            self.socket.close(0)
            self.socket = None
        self.subscribed.clear()
        self.packet = None

    def sample(self, enabled: set[str]) -> dict | None:
        if zmq is None:
            return None
        try:
            if self.socket is None:
                self.socket = zmq.Context.instance().socket(zmq.SUB)
                self.socket.rcvhwm = 2
                self.socket.maxmsgsize = 1 << 20
                self.socket.setsockopt(zmq.SUBSCRIBE, _TOPIC)
                self.socket.connect(f"ipc://{_PREFIX}{self.pid}")
            for name in self.subscribed ^ enabled:
                opt = zmq.SUBSCRIBE if name in enabled else zmq.UNSUBSCRIBE
                self.socket.setsockopt(opt, b"profile/" + name.encode("ascii"))
            self.subscribed = enabled.copy()
            for _ in range(4):
                try:
                    raw = self.socket.recv(zmq.DONTWAIT)
                except zmq.Again:
                    break
                if not raw.startswith(_TOPIC):
                    continue
                packet = json.loads(raw[len(_TOPIC) :])
                if (
                    isinstance(packet, dict)
                    and packet.get("version") == 1
                    and packet.get("pid") == self.pid
                    and packet.get("side") == self.side
                    and isinstance(packet.get("metrics"), dict)
                    and isinstance(packet.get("sensing"), dict)
                ):
                    self.packet = packet
                    self.updated = time.monotonic()
        except (ValueError, RecursionError, zmq.ZMQError):
            self.close()
        return self.packet if time.monotonic() - self.updated < 3 else None
