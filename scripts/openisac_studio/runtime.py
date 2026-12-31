"""Fixed executable lifecycle and one-second Linux runtime observations."""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import yaml

from . import executor
from .status import MODULES, PROGRAMS, Subscriber, discover
from .hardware import read, cpus
from .threads import thread_layout, _BS_DOWNLINK, _BS_UPLINK, _UE_DOWNLINK, _UE_UPLINK


def names(side, bindings):
    lookup = {}
    for label, roles in (
        ("dl", _BS_DOWNLINK if side == "bs" else _UE_DOWNLINK),
        ("ul", _BS_UPLINK if side == "bs" else _UE_UPLINK),
    ):
        for i, (role, _, _) in enumerate(roles):
            lookup[role] = f"ois-{label}{i}"
    lookup.update(main="ois-main0", sensing_process_proc="ois-bi0")
    result = {}
    for b in bindings:
        key = b.role.split(".")[1]
        if "[" in key:
            role, index = key.rstrip("]").split("[")
            tag = {
                "demod_worker": "demod",
                "ldpc_worker": "ldpc",
                "sensing_process": "dsp",
                "sensing_rx": "rx",
            }[role]
            keyname = f"ois-{tag}{index}"
        else:
            keyname = lookup.get(key)
        if keyname and b.yaml_path:
            result[keyname] = (b.role, b.core)
    return result


def tasks(pid, planned):
    result = []
    for p in Path(f"/proc/{pid}/task").glob("[0-9]*"):
        stat = read(p / "stat")
        status = read(p / "status")
        if not stat or not status:
            continue
        fields = stat.rsplit(")", 1)[1].split()
        if len(fields) < 39:
            continue
        name = read(p / "comm")
        allow = re.search(r"^Cpus_allowed_list:\s*(.+)$", status, re.M)
        allowed = cpus(allow[1]) if allow else None
        role, core = planned.get(name, (None, None))
        result.append(
            dict(
                tid=int(p.name),
                name=name,
                role=role,
                planned=core,
                allowed=allowed,
                cpu=int(fields[36]),
                priority=int(fields[37]),
                policy={0: "OTHER", 1: "FIFO", 2: "RR", 3: "BATCH", 5: "IDLE", 6: "DEADLINE"}.get(
                    int(fields[38]), "?"
                ),
                matches=allowed == [core] if core is not None and core >= 0 and allowed is not None else None,
            )
        )
    return result


def counters():
    cpu = {}
    for line in (read(Path("/proc/stat")) or "").splitlines():
        key, *values = line.split()
        if re.fullmatch(r"cpu\d+", key):
            nums = list(map(int, values[:8]))
            cpu[int(key[3:])] = (sum(nums), nums[3] + nums[4])
    irq = {}
    lines = (read(Path("/proc/interrupts")) or "").splitlines()
    if lines:
        ids = [int(i[3:]) for i in lines[0].split() if i.startswith("CPU")]
        for line in lines[1:]:
            key, _, rest = line.partition(":")
            vals = rest.split()
            if key.strip().isdigit() and len(vals) >= len(ids) and all(v.isdigit() for v in vals[: len(ids)]):
                for i, v in zip(ids, vals):
                    irq[i] = irq.get(i, 0) + int(v)
    net = {}
    for p in Path("/sys/class/net").glob("*"):
        if p.name != "lo":
            net[p.name] = {
                k: int(v)
                for k in ("rx_bytes", "tx_bytes", "rx_dropped", "tx_dropped", "rx_errors", "tx_errors")
                if (v := read(p / "statistics" / k)) and v.isdigit()
            }
    return time.monotonic(), cpu, irq, net


def measure(before, after):
    elapsed = after[0] - before[0]

    def rate(a, b):
        return round((b - a) / elapsed, 2) if a is not None and b >= a and elapsed > 0 else None

    rows = []
    for i, (total, idle) in after[1].items():
        old, wait = before[1].get(i, (total, idle))
        busy = round(100 * (1 - (idle - wait) / (total - old)), 2) if total > old and idle >= wait else None
        freq = read(Path(f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq"))
        rows.append(
            dict(
                id=i,
                load=busy,
                mhz=round(int(freq) / 1000) if freq and freq.isdigit() else None,
                irq=rate(before[2].get(i), after[2][i]) if i in after[2] else None,
            )
        )
    net = {
        name: {k: rate(before[3].get(name, {}).get(k), v) for k, v in stats.items()}
        for name, stats in after[3].items()
    }
    return dict(time=time.time(), interval=elapsed, cores=rows, net=net)


class Runtime:
    def __init__(self, build, *, program_dir=None):
        self.program_dir = program_dir or build
        self.build = build
        self.processes = {}
        self.enabled = {side: set() for side in ("bs", "ue")}
        self.external = {}
        self.latest = {}
        self.launch = {}
        self.logs = {s: deque(maxlen=500) for s in ("bs", "ue")}
        self.history = deque(maxlen=300)
        self.lock = threading.RLock()
        self.done = threading.Event()
        self.sampler = threading.Thread(target=self.sample, daemon=True)
        self.events = {}

    def available(self):
        return {
            s: [
                b
                for b, prefix in PROGRAMS.items()
                if os.access(self.program_dir / (prefix + s.upper()), os.X_OK)
            ]
            for s in ("bs", "ue")
        }

    def pump(self, side, proc):
        for line in proc.stdout:
            with self.lock:
                # Late output from a previous launch must not enter the new process log.
                if self.processes[side][0] is not proc:
                    break
                self.logs[side].append(line.rstrip()[:2048])
                for event in ("overflow", "underflow"):
                    if event in line.lower():
                        key = side + "." + event
                        self.events[key] = self.events.get(key, 0) + 1
        proc.stdout.close()

    def profile(self, side, module, enabled):
        with self.lock:
            if side not in ("bs", "ue"):
                raise ValueError("Invalid program")
            if module not in MODULES or not isinstance(enabled, bool):
                raise ValueError("Invalid profile selection")
            if enabled:
                self.enabled[side].add(module)
            else:
                self.enabled[side].discard(module)
            return self.status(brief=True)

    def start(self, side, backend, use_uhd=False, scope=False):
        with self.lock:
            if backend not in self.available().get(side, []):
                raise ValueError("Executable unavailable")
            if (side in self.processes and self.processes[side][0].poll() is None) or side in discover(
                self.build
            ):
                raise ValueError("Already running")
            path = self.program_dir / (PROGRAMS[backend] + side.upper())
            cfg = yaml.safe_load((self.build / (side.upper() + ".yaml")).read_text())
            bindings = names(side, thread_layout(cfg, side=side, backend=backend))
            env = os.environ.copy()
            if use_uhd:
                uhd = self.build / "studio-uhd.conf"
                if not uhd.is_file():
                    raise ValueError("Save the UHD configuration first")
                env["UHD_CONFIG_FILE"] = str(uhd)
            # Affinity is a tuning variable, excluded from the workload identity.
            cfg.pop("cpu_cores", None)
            for ch in cfg.get("sensing", {}).get("rx_channels", []):
                ch.pop("rx_cpu_core", None)
                ch.pop("processing_cpu_core", None)
            key = hashlib.sha256(
                json.dumps([path.name, path.stat().st_mtime_ns, cfg], sort_keys=True).encode()
            ).hexdigest()
            args = [str(path)]
            if scope:
                # Wait without loading the radio backend until systemd confirms the scope.
                args = [
                    sys.executable,
                    "-I",
                    "-c",
                    "import os,sys; sys.stdin.buffer.read(1)==b'1' and os.execv(sys.argv[1],sys.argv[1:])",
                    str(path),
                ]
            proc = subprocess.Popen(
                args,
                cwd=self.build,
                stdin=subprocess.PIPE if scope else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                env=env,
                start_new_session=True,
            )
            if scope:
                try:
                    reply = executor.call({"action": "attach", "pid": proc.pid})
                    if not reply.get("ok"):
                        raise RuntimeError(reply.get("error", "Scope unavailable"))
                    proc.stdin.write("1")
                    proc.stdin.close()
                except Exception:
                    proc.stdin.close()
                    proc.wait(timeout=5)
                    proc.stdout.close()
                    raise
            self.processes[side] = (proc, bindings, key)
            self.external.pop(side, None)
            self.latest.pop(side, None)
            self.launch[side] = dict(backend=backend, uhd=use_uhd, scope=scope)
            self.logs[side].clear()
            for event in ("overflow", "underflow"):
                self.events.pop(f"{side}.{event}", None)
            self.logs[side].append(f"{path.name} · PID {proc.pid}")
            threading.Thread(target=self.pump, args=(side, proc), daemon=True).start()
            return {"pid": proc.pid}

    def stop(self, side):
        with self.lock:
            item = self.processes.get(side)
        if item and item[0].poll() is None:
            proc = item[0]
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("SIGINT sent, process is still shutting down") from exc
        return {"ok": True}

    def sample(self):
        readers = {}
        previous = counters()
        due = time.monotonic() + 1
        try:
            while not self.done.wait(max(0, due - time.monotonic())):
                current = counters()
                point = measure(previous, current)
                previous = current
                found = discover(self.build)
                with self.lock:
                    live = {s: k for s, (proc, _, k) in self.processes.items() if proc.poll() is None}
                    self.external = {s: item for s, item in found.items() if s not in live}
                    pids = {s: self.processes[s][0].pid for s in live}
                    for side, (pid, backend) in self.external.items():
                        pids[side] = pid
                        live[side] = f"external-{backend}-{pid}"
                    enabled = {s: self.enabled[s].copy() for s in pids}
                    point.update(workload=live, events=self.events.copy())
                    self.history.append(point)
                for side in list(readers):
                    if readers[side].pid != pids.get(side):
                        readers.pop(side).close()
                packets = {}
                for side, pid in pids.items():
                    if side not in readers:
                        readers[side] = Subscriber(side, pid)
                    packets[side] = readers[side].sample(enabled[side])
                with self.lock:
                    self.latest = packets
                due = max(due + 1, time.monotonic() + 0.05)
        finally:
            for reader in readers.values():
                reader.close()

    def status(self, brief=False):
        with self.lock:
            programs = {}
            for side in self.processes.keys() | self.external.keys():
                managed = side not in self.external
                if managed:
                    proc, planned, _ = self.processes[side]
                    pid, code = proc.pid, proc.poll()
                    launch = self.launch[side]
                else:
                    pid, backend = self.external[side]
                    code, planned = None, {}
                    launch = dict(backend=backend)
                packet = self.latest.get(side) or {}
                if code is not None or packet.get("pid") != pid:
                    packet = {}
                metrics = packet.get("metrics", {})
                programs[side] = dict(
                    **launch,
                    pid=pid,
                    managed=managed,
                    profile_ready=bool(packet),
                    metrics={k: metrics[k] for k in self.enabled[side] if k in metrics},
                    sensing=packet.get("sensing"),
                    code=code,
                    threads=tasks(pid, planned) if code is None and not brief else [],
                    logs=[] if brief or not managed else list(self.logs[side])[-60:],
                )
            return dict(
                programs=programs,
                profiling={s: sorted(enabled) for s, enabled in self.enabled.items()},
                available=self.available(),
                uhd_config=(self.build / "studio-uhd.conf").is_file(),
                point=self.history[-1] if self.history and not brief else None,
            )

    def compare(self, count, save):
        if not 2 <= count <= 300:
            raise ValueError("Choose 2–300 samples")
        with self.lock:
            points = list(self.history)[-count:]
        if (
            len(points) != count
            or not points[0]["workload"]
            or any(p["workload"] != points[0]["workload"] for p in points)
        ):
            raise ValueError("Wait for a full window with one stable workload")

        def mean(vals):
            return round(sum(vals) / len(vals), 2) if vals and None not in vals else None

        per_cpu = {c["id"]: [] for c in points[0]["cores"]}
        for p in points:
            for c in p["cores"]:
                if c["id"] in per_cpu:
                    per_cpu[c["id"]].append(c)
        report = dict(
            samples=count,
            workload=points[0]["workload"],
            cores={
                str(i): {
                    k: mean([c[k] for c in rows]) if len(rows) == count else None for k in ("load", "irq")
                }
                for i, rows in per_cpu.items()
            },
            net={
                name: {k: mean([p["net"].get(name, {}).get(k) for p in points]) for k in stats}
                for name, stats in points[0]["net"].items()
            },
        )
        path = self.build / "studio-baseline.json"
        if save:
            path.write_text(json.dumps(report, indent=2))
            return {"baseline": report}
        baseline = json.loads(path.read_text())
        if baseline["workload"] != report["workload"] or baseline["samples"] != count:
            raise ValueError("Baseline workload or window differs")
        (self.build / "studio-comparison.json").write_text(
            json.dumps({"baseline": baseline, "current": report}, indent=2)
        )
        return {"baseline": baseline, "current": report}

    def close(self):
        self.done.set()
        for side in tuple(self.processes):
            self.stop(side)
        if self.sampler.is_alive():
            self.sampler.join(timeout=2)
