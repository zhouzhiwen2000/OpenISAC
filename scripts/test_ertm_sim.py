#!/usr/bin/env python3
"""Exercise signed BS DUTI and eRTM reports without sending any downlink UDP data."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import resource
import signal
import socket
import statistics
import subprocess
import tempfile
import time

import yaml
import zmq

from sensing_runtime_protocol import (
    BS_DL_UL_TIMING_DIFF_COMMAND,
    CTRL_HEADER,
    REQ_HEADER,
    REQUEST_PACKET_STRUCT,
    build_control_command,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT = re.compile(r"\bDUTI_M=(-?\d+),.*?\bTO_UE_samples=([^,\s]+)")


def prepare(directory: Path, *, bi_sensing: bool = True, profile: bool = False) -> int:
    """Stage the stock SIM timing profile with independent ports and diagnostic logging."""
    used = set()

    def port(udp=False):
        while True:
            with socket.socket(type=socket.SOCK_DGRAM if udp else socket.SOCK_STREAM) as sock:
                sock.bind(("0.0.0.0", 0))
                number = sock.getsockname()[1]
            if number not in used:
                used.add(number)
                return number

    for role in ("BS", "UE"):
        cfg = yaml.safe_load((ROOT / "config" / f"{role}_Sim_eRTM.yaml").read_text())
        if cfg["radio"]["radio_backend"] != "sim":
            raise ValueError("eRTM regression requires SIM radios")
        cfg["simulation"]["session"] = directory.name
        cfg["logging"]["default_level"] = "info"
        if role == "UE":
            cfg["sensing"]["bi_enabled"] = bi_sensing
            if profile:
                cfg["logging"]["modules"]["demod_profiling"] = "info"
        network = cfg["network_output"]
        for key in network:
            if key.endswith("_port"):
                network[key] = port(key.startswith("udp_"))
            elif key.endswith("_ip"):
                network[key] = "127.0.0.1"
        if role == "BS":
            cfg["simulation"]["control_port"] = port()
            control = network["control_port"]
        (directory / f"{role}.yaml").write_text(yaml.safe_dump(cfg))
    return control


def check_duti_reply(cmd: zmq.Socket, expected: int) -> None:
    """Read the control target independently of the per-frame eRTM observations."""
    cmd.send(REQUEST_PACKET_STRUCT.pack(REQ_HEADER, BS_DL_UL_TIMING_DIFF_COMMAND, 0))
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if not cmd.poll(100, zmq.POLLIN):
            continue
        packet = cmd.recv()
        if len(packet) != REQUEST_PACKET_STRUCT.size:
            continue
        header, command, value = REQUEST_PACKET_STRUCT.unpack(packet)
        if (header, command) == (CTRL_HEADER, BS_DL_UL_TIMING_DIFF_COMMAND):
            if value != expected:
                raise RuntimeError(f"DUTI readback {value}, expected {expected} samples")
            return
    raise TimeoutError("No DUTI control reply")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument(
        "--no-bi-sensing", action="store_true", help="Verify eRTM without the bistatic pipeline"
    )
    parser.add_argument("--profile", action="store_true", help="Enable CPU demodulation timing logs")
    parser.add_argument("--bs", default="BS")
    parser.add_argument("--ue", default="UE")
    parser.add_argument(
        "--startup-duti", action="store_true", help="Set DUTI to +10 before the BS finishes prefilling"
    )
    args = parser.parse_args()
    directory = Path(tempfile.mkdtemp(prefix="openisac-ertm-"))
    print(f"Logs in {directory}", flush=True)
    control = prepare(directory, bi_sensing=not args.no_bi_sensing, profile=args.profile)
    processes = []
    # SIM does not require locked memory. A finite nonzero limit can make
    # mlockall(MCL_FUTURE) succeed but prevent later thread creation.
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != resource.RLIM_INFINITY:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (0, hard))
    try:
        for role, binary in (("ChannelSimulator", "ChannelSimulator"), ("UE", args.ue), ("BS", args.bs)):
            with (directory / f"{role}.log").open("w") as log:
                processes.append(
                    subprocess.Popen(
                        [args.build_dir.resolve() / binary],
                        cwd=directory,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
            if role != "BS":
                time.sleep(0.5)

        with zmq.Context.instance().socket(zmq.DEALER) as cmd:
            cmd.linger = 0
            cmd.reconnect_ivl = 5
            cmd.connect(f"tcp://127.0.0.1:{control}")
            offset = 0
            first = 10 if args.startup_duti else -10
            for stage, duti in enumerate((first, 0, 10, -10)):
                if stage or args.startup_duti:
                    cmd.send(build_control_command(BS_DL_UL_TIMING_DIFF_COMMAND, duti))
                # Wait for reports tagged with the new measurement-time DUTI.
                # Ignore reports still in flight from the previous window.
                deadline = time.monotonic() + (15 if stage else 45)
                while True:
                    for proc in processes:
                        if proc.poll() is not None:
                            raise RuntimeError(f"{proc.args[0]} exited with status {proc.returncode}")
                    data = (directory / "UE.log").read_text(errors="replace")
                    reports = REPORT.findall(data[: data.rfind("\n")])
                    values = [float(x) for k, x in reports[offset:] if int(k) == duti]
                    if len(values) >= 32:
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Only {len(values)} reports for DUTI={duti}")
                    time.sleep(0.1)
                offset = len(reports)
                check_duti_reply(cmd, duti)
                if args.startup_duti and stage == 0:
                    startup = (directory / "BS.log").read_text(errors="replace")
                    accepted = startup.find("DUTI (DL/UL timing difference) set to 10 samples")
                    if not 0 <= accepted < startup.find("[Start] Modulation prefilled"):
                        raise RuntimeError("DUTI command missed the BS startup window")
                if not all(abs(x - 10) <= 0.15 for x in values):
                    raise RuntimeError(f"Incorrect TO_UE at DUTI={duti}, expected 10 samples")
                print(
                    f"DUTI={duti} reports={len(values)} median={statistics.median(values):.3f} "
                    f"range=[{min(values):.3f}, {max(values):.3f}]",
                    flush=True,
                )
        if ("Bistatic sensing disabled by config." in data) != args.no_bi_sensing:
            raise RuntimeError("Unexpected UE bistatic sensing state")
        if args.no_bi_sensing and "using los_tracking delay" in data:
            raise RuntimeError("UE ran sensing delay correction with bistatic sensing disabled")
        bs = (directory / "BS.log").read_text(errors="replace")
        if "Identity SIB DOUBLE-CHECK FAIL" in bs or "Identity SIB MATCH" not in bs:
            raise RuntimeError("Invalid uplink frame identity")
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
        for proc in processes:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
