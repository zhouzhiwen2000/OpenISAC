#!/usr/bin/env python3
"""Verify UDP payloads through the local simulator and selectable BS/UE binaries.

Examples:
  python3 scripts/test_modulation_sim.py --bs BS --ue UE
  python3 scripts/test_modulation_sim.py --direction uplink --code-rate 3/4
Creates isolated YAML files and logs; never edits build/BS.yaml or build/UE.yaml.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import resource
import select
import signal
import socket
import struct
import subprocess
import tempfile
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
# Use a local loopback alias: WSL may route 127.0.0.1 through its Windows proxy,
# which can discard fragmented UDP datagrams before they reach the backend.
MODES = ("BPSK", "QPSK", "8PSK", "16QAM", "32QAM", "64QAM")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--bs", default="BS")
    parser.add_argument("--ue", default="UE")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--cpu-precision", choices=("q16", "float32"), default="q16")
    parser.add_argument("--code-rate", choices=("1/2", "2/3", "3/4"), default="1/2")
    parser.add_argument("--code-mode", choices=("short", "long", "nr_bg2"), default="short")
    parser.add_argument("--long-info-bits", type=int, choices=(13320, 14400), default=14400)
    parser.add_argument("--outer-code", choices=("none", "bch2_crc24", "bch4_crc24"), default="none")
    parser.add_argument("--direction", choices=("downlink", "uplink"), default="downlink")
    parser.add_argument(
        "--arq", action="store_true", help="Enable ARQ in the tested direction and verify ACK releases"
    )
    parser.add_argument(
        "--arq-rto-ms", type=int, default=2500, help="ARQ timeout for the paced 2 MS/s simulation"
    )
    parser.add_argument("--payload-bytes", type=int, default=1316)
    parser.add_argument(
        "--measure",
        action="store_true",
        help="Poll UDP during pacing and report host send-to-receive latency and achieved payload rate",
    )
    parser.add_argument("--packets", type=int, default=40)
    parser.add_argument(
        "--pin-cpus",
        type=int,
        nargs="+",
        help="Bind test backend threads to these host CPU IDs (split BS/UE)",
    )
    args = parser.parse_args()
    duplex = args.direction == "uplink" or args.arq
    if args.arq and args.arq_rto_ms <= 0:
        parser.error("--arq-rto-ms must be positive")
    if not 8 <= args.payload_bytes <= 65507 or args.packets < 1:
        parser.error("payload bytes must be 8..65507 and packets must be positive")
    if args.code_mode == "nr_bg2":
        if args.modes == MODES:
            args.modes = ["QPSK"]
        if args.modes != ["QPSK"] or args.code_rate != "1/2" or args.outer_code != "none":
            parser.error("nr_bg2 requires QPSK, rate 1/2 and outer code none")
    # The simulator needs no page locking. A small, nonzero limit can allow
    # MCL_FUTURE initially, then prevent ZeroMQ from creating its threads.
    # Change only this test process and its children, preserving the hard limit.
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != resource.RLIM_INFINITY:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (0, hard))
    build = args.build_dir.resolve()
    for binary in ("ChannelSimulator", args.bs, args.ue):
        if not (build / binary).is_file():
            parser.error(f"missing executable: {build / binary}")
    output = Path(tempfile.mkdtemp(prefix="openisac-modulation-"))
    print(f"Results: {output}", flush=True)
    used_ports: set[int] = set()

    def free_port() -> int:
        while True:
            with socket.socket() as sock:
                # Backend PUB sockets bind all interfaces; also exclude ports
                # occupied by services listening only on another loopback IP.
                sock.bind(("0.0.0.0", 0))
                number = sock.getsockname()[1]
            if all(abs(number - other) >= 5 for other in used_ports):
                used_ports.add(number)
                return number

    results = []
    for index, mode in enumerate(args.modes):
        run = output / f"{index}-{mode}"
        session = f"modulation_test_{os.getpid()}_{index}"
        udp_in, udp_out = free_port(), free_port()
        downlink_in, downlink_out = (
            (free_port(), free_port()) if args.direction == "uplink" else (udp_in, udp_out)
        )
        for role in ("BS", "UE"):
            directory = run / role.lower()
            directory.mkdir(parents=True)
            preset = f"{role}_Sim_Duplex.yaml" if duplex else f"{role}_Sim.yaml"
            config = yaml.safe_load((ROOT / "config" / preset).read_text())
            config["modulation"] = {"scheme": mode}
            config["rf_sampling"].update(sample_rate=2_000_000, bandwidth=2_000_000)
            config["simulation"].update(
                session=session,
                enable_sensing_rx=False,
                enable_uplink=duplex,
                cfo_hz=0,
                target_snr_db=40,
                targets=[],
                bistatic_targets=[],
                pacing_enabled=True,
                control_port=free_port(),
            )
            config["ofdm_frame"]["midframe_pilot_symbols"] = []
            config["uplink"].update(
                enabled=duplex,
                symbol_start=50,
                symbol_count=50 if duplex else 0,
            )
            if args.code_mode == "nr_bg2":
                config["sensing"]["doppler_fft_size"] = 128
                config["ofdm_frame"].update(
                    fft_size=1024,
                    cp_length=128,
                    num_symbols=128,
                    sensing_symbol_num=128,
                )
                config["uplink"].update(symbol_start=112, symbol_count=16 if duplex else 0)
            if duplex:
                config["uplink"]["bs_dl_ul_timing_diff" if role == "BS" else "ue_timing_advance"] = 0
                # Force partial writes and backpressure before the timed UL
                # start: this ring holds less than the BS/UE startup offset.
                config["simulation"]["ring_capacity_samples"] = 1048576
            config["cpu_cores"] = {
                "downlink_cpu_cores": [-1] * (4 if role == "BS" else 3),
                "demod_worker_cpu_cores": [-1, -1],
                "ldpc_worker_cpu_cores": [-1, -1],
                "main_cpu_core": -1,
                "sensing_cpu_cores": [-1],
                "uplink_cpu_cores": [-1] * (3 if role == "BS" else 4),
            }
            if args.pin_cpus:
                available = set(os.sched_getaffinity(0))
                if any(cpu not in available for cpu in args.pin_cpus) or len(args.pin_cpus) < 2:
                    parser.error("--pin-cpus needs at least two available host CPU IDs")
                split = len(args.pin_cpus) // 2
                cores = args.pin_cpus[:split] if role == "BS" else args.pin_cpus[split:]
                for key, value in config["cpu_cores"].items():
                    config["cpu_cores"][key] = (
                        [cores[i % len(cores)] for i in range(len(value))]
                        if isinstance(value, list)
                        else cores[-1]
                    )
            config["ldpc"] = {
                "code_rate": args.code_rate,
                "code_mode": args.code_mode,
                "long_info_bits": args.long_info_bits,
                "outer_code": args.outer_code,
                "fixed_point": args.cpu_precision == "q16",
                "fixed_point_scale": 16,
                "decoder_iterations": 12,
                "nms_normalization_factor": 0.75,
            }
            config["logging"] = {"default_level": "warn", "force_error": True}
            if args.arq:
                config[args.direction].update(arq_enabled=True, arq_window_packets=64)
                if (role == "UE") == (args.direction == "uplink"):
                    config[args.direction]["arq_retransmit_timeout_ms"] = args.arq_rto_ms
                config["logging"]["modules"] = {"arq": "debug", "air_frame": "info"}
            network = config["network_output"]
            for key in network:
                if key.endswith("_port"):
                    network[key] = free_port()
            network.update(
                udp_input_ip="127.0.0.2",
                udp_input_port=udp_in,
                udp_output_ip="127.0.0.2",
                udp_output_port=udp_out,
            )
            if args.direction == "uplink":
                network["udp_input_port" if role == "BS" else "udp_output_port"] = (
                    downlink_in if role == "BS" else downlink_out
                )
            if args.arq and args.direction == "downlink":
                network["udp_output_port" if role == "BS" else "udp_input_port"] = free_port()
            if role == "BS":
                config["sensing"].update(rx_channel_count=0, rx_channels=[])
            else:
                config["sync_tracking"].update(
                    predictive_delay=False, sync_cfo_alias_search_range_hz=20000, desired_peak_pos=0
                )
            (directory / f"{role}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        processes: list[subprocess.Popen] = []
        logs = []
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        rx.bind(("127.0.0.2", udp_out))
        rx.setblocking(False)

        def launch(name: str, argv: list[str], directory: Path) -> None:
            log = (run / f"{name}.log").open("w")
            logs.append(log)
            processes.append(
                subprocess.Popen(
                    argv, cwd=directory, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            )

        def collect() -> list[bytes]:
            if any(process.poll() is not None for process in processes):
                raise RuntimeError(f"backend exited; inspect {run}")
            packets = []
            while True:
                try:
                    packets.append(rx.recv(65536))
                except BlockingIOError:
                    return packets

        try:
            launch("sim", [str(build / "ChannelSimulator"), str(run / "bs/BS.yaml")], run / "bs")
            time.sleep(0.5)
            launch("ue", [str(build / args.ue)], run / "ue")
            time.sleep(0.5)
            launch("bs", [str(build / args.bs)], run / "bs")
            if args.arq:
                deadline = time.monotonic() + 25
                while "SIB anchor installed on RX" not in (run / "ue.log").read_text(errors="replace"):
                    collect()
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"no uplink time anchor; inspect {run}")
                    time.sleep(0.05)
            warmup = b"OPENISAC_MODULATION_PROBE" + bytes(range(256)) * 5
            warmup = warmup[: args.payload_bytes]
            deadline = time.monotonic() + 25
            probes = 0
            while time.monotonic() < deadline:
                if not args.arq or probes == 0:
                    tx.sendto(warmup, ("127.0.0.2", udp_in))
                    probes += 1
                time.sleep(0.1)
                if warmup in collect():
                    break
            else:
                raise RuntimeError(f"no decoded warmup packet; inspect {run}")
            expected = {
                number: struct.pack("<Q", number)
                + bytes((number + offset * 37) & 255 for offset in range(args.payload_bytes - 8))
                for number in range(args.packets)
            }
            received: set[int] = set()
            sent_at: dict[int, float] = {}
            arrived_at: dict[int, float] = {}
            corrupt = 0

            def record() -> None:
                nonlocal corrupt
                for data in collect():
                    if data == warmup:
                        continue
                    number = struct.unpack_from("<Q", data)[0] if len(data) >= 8 else -1
                    if number in expected and data == expected[number]:
                        if args.measure and number in sent_at:
                            arrived_at.setdefault(number, time.monotonic())
                        received.add(number)
                    else:
                        corrupt += 1

            def receive_during(seconds: float) -> None:
                if args.measure:
                    end = time.monotonic() + seconds
                    while (remaining := end - time.monotonic()) > 0:
                        readable, _, _ = select.select([rx], [], [], remaining)
                        if not readable:
                            break
                        record()
                else:
                    time.sleep(seconds)
                record()

            for number, data in expected.items():
                if args.measure:
                    sent_at[number] = time.monotonic()
                tx.sendto(data, ("127.0.0.2", udp_in))
                receive_during(0.07)
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline and len(received) < args.packets:
                receive_during(0.05)
            ack_stats = {}
            if args.arq:
                transmitter = run / ("ue.log" if args.direction == "uplink" else "bs.log")
                deadline = time.monotonic() + 8
                while True:
                    record()
                    trace = transmitter.read_text(errors="replace")
                    releases = re.findall(r"\[ARQ ACK\] base=(\d+) released=(\d+)", trace)
                    released = sum(int(count) for _, count in releases)
                    if "max retries exceeded" in trace or time.monotonic() > deadline:
                        raise RuntimeError(
                            f"ARQ released {released}/{probes + args.packets}, last ACKs {releases[-4:]}; inspect {run}"
                        )
                    if released == probes + args.packets:
                        break
                    time.sleep(0.05)
                ack_stats = {
                    "probes": probes,
                    "ack_released": released,
                    "last_ack_base": int(releases[-1][0]),
                }
            # Check before SIGINT: shutdown may legitimately interrupt a send.
            if args.direction == "uplink":
                ue_log = (run / "ue.log").read_text()
                if "short send" in ue_log or "shared_restart_begin" in ue_log:
                    raise RuntimeError(f"uplink transport/restart regression; inspect {run}")
            result = {
                "modulation": mode,
                "sent": args.packets,
                "received": len(received),
                "corrupt": corrupt,
                "logs": str(run),
                **ack_stats,
            }
            if args.measure and arrived_at:
                latency_ms = sorted(1000 * (when - sent_at[i]) for i, when in arrived_at.items())
                elapsed = max(arrived_at.values()) - sent_at[0]
                result.update(
                    udp_p50_ms=round(latency_ms[math.ceil(0.50 * len(latency_ms)) - 1], 3),
                    udp_p95_ms=round(latency_ms[math.ceil(0.95 * len(latency_ms)) - 1], 3),
                    udp_payload_mbps=round(len(arrived_at) * args.payload_bytes * 8 / elapsed / 1e6, 6),
                    udp_lost=args.packets - len(arrived_at),
                )
            results.append(result)
            (output / "summary.json").write_text(
                json.dumps({"options": vars(args) | {"build_dir": str(build)}, "results": results}, indent=2)
                + "\n"
            )
            print(json.dumps(result), flush=True)
            if len(received) != args.packets or corrupt:
                raise RuntimeError(f"UDP payload comparison failed; inspect {run}")
        finally:
            # Stop only this test's children; the simulator remains alive until the backends stop.
            for process in processes[1:]:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGINT)
            for process in processes[1:]:
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            if processes:
                simulator = processes[0]
                if simulator.poll() is None:
                    os.killpg(simulator.pid, signal.SIGINT)
                try:
                    simulator.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(simulator.pid, signal.SIGKILL)
                    simulator.wait()
            for log in logs:
                log.close()
            rx.close()
            tx.close()
            for path in Path("/dev/shm").glob(f"*{session}*"):
                if path.is_file():
                    path.unlink()


if __name__ == "__main__":
    main()
