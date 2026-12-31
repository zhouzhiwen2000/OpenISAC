from __future__ import annotations

import copy
import csv
import datetime as dt
import math
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Iterable

import yaml

if __package__:
    from .openisac_studio.threads import thread_layout
else:
    from openisac_studio.threads import thread_layout


# Benchmark sweeps work with scalar overrides. Keep this adapter at their I/O
# boundary so the generated files use the same sections as ConfigLoader.cpp.
_SWEEP_FIELDS = {
    "rf_sampling": ("sample_rate", "bandwidth", "rx_gain", "rx_agc_enable"),
    "downlink": ("tx_gain",),
    "ofdm_frame": ("fft_size", "cp_length", "num_symbols", "sensing_symbol_num", "pilot_positions"),
    "sync_tracking": ("desired_peak_pos",),
    "sensing": ("range_fft_size", "doppler_fft_size"),
    "network_output": ("control_port", "udp_input_port", "mono_sensing_output_enabled"),
    "measurement": (
        "measurement_enable",
        "measurement_mode",
        "measurement_run_id",
        "measurement_output_dir",
        "measurement_payload_bytes",
        "measurement_prbs_seed",
        "measurement_packets_per_point",
    ),
}


def benchmark_cpu_spec(*configs: tuple[str, dict]) -> str:
    """Benchmarks reserve every explicitly bound role, including compute workers."""
    cpus = {t.core for side, cfg in configs for t in thread_layout(cfg, side=side) if t.core >= 0}
    if not cpus:
        raise RuntimeError("Benchmark configs must define at least one non-negative module CPU entry.")
    return ",".join(str(cpu) for cpu in sorted(cpus))


def benchmark_role_map(cfg: dict, side: str, pid: int) -> dict[tuple[int, str], str]:
    """Keep existing CSV role names. A shared affinity cannot identify one thread."""
    labels = {
        "bs.tx_proc": "bs:_tx_proc",
        "bs.modulation": "bs:_modulation_proc",
        "bs.ldpc_encode": "bs:_ldpc_encode_proc",
        "bs.udp_recv": "bs:_udp_recv_proc",
        "bs.rx_ingest": "bs:uplink_rx_ingest_proc",
        "bs.signal": "bs:uplink_signal_proc",
        "bs.decode": "bs:uplink_decode_proc",
        "ue.tx_encode": "debs:uplink_ldpc_encode_proc",
        "ue.tx_mod": "debs:uplink_mod_proc",
        "ue.tx_send": "debs:uplink_tx_proc",
        "ue.udp_recv": "debs:uplink_udp_recv_proc",
    }
    by_core: dict[int, list[str]] = {}
    for thread in thread_layout(cfg, side=side):
        if thread.core < 0:
            continue
        if thread.channels:
            loop = "sensing_rx" if thread.module == "sensing_rx" else "sensing_process"
            name = f"bs:{loop}_loop_ch{thread.channels[0]}"
        else:
            name = labels.get(thread.role, thread.role.replace("ue.", "debs:").replace("bs.", "bs:"))
        by_core.setdefault(thread.core, []).append(name)
    return {(pid, str(core)): "+".join(names) for core, names in by_core.items()}


def generate_uniform_pilot_positions(fft_size: int, num_pilots: int = 16) -> list[int]:
    if fft_size <= 0 or num_pilots <= 0:
        return []
    positions: list[int] = []
    for idx in range(1, num_pilots + 1):
        pilot_before_shift = round(fft_size / (num_pilots + 1) * idx - 1)
        positions.append((pilot_before_shift + fft_size // 2) % fft_size)
    return positions


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    # Older benchmark presets placed affinity vectors in their processing sections.
    for section, keys in (
        (
            "downlink",
            ("downlink_cpu_cores", "sensing_cpu_cores", "demod_worker_cpu_cores", "ldpc_worker_cpu_cores"),
        ),
        ("uplink", ("uplink_cpu_cores",)),
        ("runtime", ("main_cpu_core",)),
    ):
        for key in keys:
            if key in data.get(section, {}):
                data.setdefault("cpu_cores", {}).setdefault(key, data[section].pop(key))
    rf = data.get("rf_sampling", {})
    if "center_freq" in rf:
        data.setdefault("downlink", {}).setdefault("center_freq", rf.pop("center_freq"))
    for section, keys in _SWEEP_FIELDS.items():
        for key in keys:
            if key in data.get(section, {}):
                data[key] = data[section].pop(key)
    return data


def save_yaml(path: Path, data: dict) -> None:
    sections = copy.deepcopy(data)
    for section, keys in _SWEEP_FIELDS.items():
        for key in keys:
            if key in sections:
                sections.setdefault(section, {})[key] = sections.pop(key)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(sections, handle, sort_keys=False)


def configure_logging(
    cfg: dict,
    module_levels: dict[str, str] | None = None,
    default_level: str = "warn",
) -> None:
    """Keep benchmark logs quiet while explicitly enabling required reports."""
    logging_cfg = cfg.get("logging")
    if not isinstance(logging_cfg, dict):
        logging_cfg = {}
        cfg["logging"] = logging_cfg
    logging_cfg.setdefault("default_level", default_level)
    logging_cfg.setdefault("timestamps", False)
    logging_cfg.setdefault("force_error", True)

    modules = logging_cfg.get("modules")
    if not isinstance(modules, dict):
        modules = {}
        logging_cfg["modules"] = modules
    if module_levels:
        modules.update(module_levels)


def configure_measurement(
    cfg: dict,
    run_id: str,
    output_dir: Path,
    payload_bytes: int,
    prbs_seed: int,
    packets_per_point: int,
) -> None:
    cfg["measurement_enable"] = True
    cfg["measurement_mode"] = "internal_prbs"
    cfg["measurement_run_id"] = run_id
    cfg["measurement_output_dir"] = str(output_dir)
    cfg["measurement_payload_bytes"] = int(payload_bytes)
    cfg["measurement_prbs_seed"] = int(prbs_seed)
    cfg["measurement_packets_per_point"] = int(packets_per_point)


def ensure_distinct_control_ports(mod_cfg: dict, demod_cfg: dict) -> None:
    mod_port = int(mod_cfg.get("control_port", 9999))
    demod_port = int(demod_cfg.get("control_port", 10001))
    if mod_port == demod_port:
        demod_cfg["control_port"] = mod_port + 1


def estimate_single_frame_payload_limit(cfg: dict) -> int:
    # Matches the fixed CPU LDPC path in BS/UE:
    # make_ldpc_5041008_cfg() => K=504 information bits, N=1008 coded bits.
    ldpc_k_bits = 504
    ldpc_n_bits = 1008
    bytes_per_ldpc_block = (ldpc_k_bits + 7) // 8
    fft_size = int(cfg.get("fft_size", 1024))
    num_symbols = int(cfg.get("num_symbols", 100))
    pilot_positions = cfg.get("pilot_positions", [])
    data_subcarriers = max(0, fft_size - len(pilot_positions))
    frame_coded_bits = max(0, num_symbols - 1) * data_subcarriers * 2
    usable_payload_bits = max(0, frame_coded_bits - ldpc_n_bits)
    payload_blocks = usable_payload_bits // ldpc_n_bits
    return payload_blocks * bytes_per_ldpc_block


def apply_fft_sample_rate_sweep(
    mod_cfg: dict,
    demod_cfg: dict,
    sample_rate: float,
    fft_size: int,
    num_pilots: int = 16,
) -> None:
    pilot_positions = generate_uniform_pilot_positions(fft_size, num_pilots=num_pilots)
    seen_cfg_ids: set[int] = set()
    for cfg in (mod_cfg, demod_cfg):
        cfg_id = id(cfg)
        if cfg_id in seen_cfg_ids:
            continue
        seen_cfg_ids.add(cfg_id)

        base_fft_size = int(cfg.get("fft_size", 1024))
        base_cp_length = int(cfg.get("cp_length", 128))
        base_num_symbols = int(cfg.get("num_symbols", 100))
        base_symbol_samples = base_fft_size + base_cp_length
        base_frame_samples = max(1, base_num_symbols * base_symbol_samples)
        cp_ratio = (base_cp_length / base_fft_size) if base_fft_size > 0 else 0.125

        new_cp_length = max(1, int(round(fft_size * cp_ratio)))
        new_symbol_samples = fft_size + new_cp_length
        new_num_symbols = max(1, int(round(base_frame_samples / new_symbol_samples)))

        cfg["sample_rate"] = float(sample_rate)
        cfg["bandwidth"] = float(sample_rate)
        cfg["fft_size"] = int(fft_size)
        cfg["cp_length"] = new_cp_length
        cfg["num_symbols"] = new_num_symbols
        if "desired_peak_pos" in cfg:
            base_desired_peak_pos = int(cfg.get("desired_peak_pos", 0))
            if base_cp_length > 0:
                scaled_desired_peak_pos = int(round(base_desired_peak_pos * new_cp_length / base_cp_length))
            else:
                scaled_desired_peak_pos = base_desired_peak_pos
            cfg["desired_peak_pos"] = max(0, min(new_cp_length - 1, scaled_desired_peak_pos))
        if "sensing_symbol_num" in cfg:
            cfg["sensing_symbol_num"] = new_num_symbols
            if "doppler_fft_size" in cfg:
                cfg["doppler_fft_size"] = max(int(cfg.get("doppler_fft_size", 0)), new_num_symbols)
        cfg["pilot_positions"] = pilot_positions


def terminate_process_tree(proc: subprocess.Popen[bytes], timeout_s: float = 10.0) -> bytes:
    if proc.poll() is None:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        try:
            return proc.communicate(timeout=timeout_s)[0]
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            return proc.communicate(timeout=timeout_s)[0]
    return proc.communicate()[0]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_float(value: str | None, default: float = math.nan) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def mean_of(rows: Iterable[dict[str, str]], key: str) -> float:
    values = [parse_float(row.get(key)) for row in rows]
    values = [value for value in values if not math.isnan(value)]
    return sum(values) / len(values) if values else math.nan


def peak_of(rows: Iterable[dict[str, str]], key: str) -> float:
    values = [parse_float(row.get(key)) for row in rows]
    values = [value for value in values if not math.isnan(value)]
    return max(values) if values else math.nan


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_total_cpu_ticks() -> tuple[int, int]:
    with Path("/proc/stat").open("r", encoding="utf-8") as handle:
        first = handle.readline().strip().split()
    values = [int(x) for x in first[1:]]
    total = sum(values)
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return total, idle


def read_process_ticks(pid: int) -> int | None:
    stat_path = Path("/proc") / str(pid) / "stat"
    parsed = read_proc_stat(stat_path)
    if parsed is None:
        return None
    return parsed["ticks"]


def read_proc_stat(stat_path: Path) -> dict[str, object] | None:
    if not stat_path.exists():
        return None
    content = stat_path.read_text(encoding="utf-8").strip()
    after_paren = content[content.rfind(")") + 2 :]
    fields = after_paren.split()
    if len(fields) < 39:
        return None
    utime = int(fields[11])
    stime = int(fields[12])
    processor = int(fields[36])
    return {
        "ticks": utime + stime,
        "processor": processor,
    }


def read_task_comm(pid: int, tid: int) -> str:
    comm_path = Path("/proc") / str(pid) / "task" / str(tid) / "comm"
    try:
        return comm_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def read_task_allowed_cpus(pid: int, tid: int) -> str:
    status_path = Path("/proc") / str(pid) / "task" / str(tid) / "status"
    try:
        with status_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("Cpus_allowed_list:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        return ""
    return ""


def read_thread_snapshot(pids: list[int]) -> dict[tuple[int, int], dict[str, object]]:
    snapshot: dict[tuple[int, int], dict[str, object]] = {}
    for pid in pids:
        task_dir = Path("/proc") / str(pid) / "task"
        if not task_dir.exists():
            continue
        try:
            tids = [int(entry.name) for entry in task_dir.iterdir() if entry.name.isdigit()]
        except OSError:
            continue
        for tid in tids:
            stat_path = task_dir / str(tid) / "stat"
            parsed = read_proc_stat(stat_path)
            if parsed is None:
                continue
            snapshot[(pid, tid)] = {
                "ticks": int(parsed["ticks"]),
                "processor": int(parsed["processor"]),
                "comm": read_task_comm(pid, tid),
                "allowed_cpus": read_task_allowed_cpus(pid, tid),
            }
    return snapshot


def sample_cpu_usage_with_threads(
    pids: list[int],
    duration_s: float,
    interval_s: float,
) -> tuple[list[dict[str, float]], list[dict[str, object]]]:
    cpu_count = os.cpu_count() or 1
    samples: list[dict[str, float]] = []
    thread_acc: dict[tuple[int, int], dict[str, object]] = {}
    prev_total, prev_idle = read_total_cpu_ticks()
    prev_proc = sum(read_process_ticks(pid) or 0 for pid in pids)
    prev_threads = read_thread_snapshot(pids)
    deadline = time.time() + duration_s

    while time.time() < deadline:
        time.sleep(interval_s)
        curr_total, curr_idle = read_total_cpu_ticks()
        curr_proc = sum(read_process_ticks(pid) or 0 for pid in pids)
        curr_threads = read_thread_snapshot(pids)
        delta_total = curr_total - prev_total
        delta_idle = curr_idle - prev_idle
        delta_proc = curr_proc - prev_proc
        prev_total, prev_idle, prev_proc = curr_total, curr_idle, curr_proc
        if delta_total <= 0:
            prev_threads = curr_threads
            continue

        proc_cpu_pct = 100.0 * cpu_count * delta_proc / delta_total
        host_cpu_pct = 100.0 * (1.0 - delta_idle / delta_total)
        samples.append(
            {
                "proc_cpu_pct": proc_cpu_pct,
                "host_cpu_pct": host_cpu_pct,
            }
        )

        common_keys = set(prev_threads).intersection(curr_threads)
        for key in common_keys:
            prev_info = prev_threads[key]
            curr_info = curr_threads[key]
            delta_ticks = int(curr_info["ticks"]) - int(prev_info["ticks"])
            if delta_ticks < 0:
                continue
            thread_cpu_pct = 100.0 * cpu_count * delta_ticks / delta_total
            if key not in thread_acc:
                pid, tid = key
                thread_acc[key] = {
                    "pid": pid,
                    "tid": tid,
                    "comm": curr_info["comm"],
                    "allowed_cpus": curr_info["allowed_cpus"],
                    "last_processor": curr_info["processor"],
                    "sum_cpu_pct": 0.0,
                    "peak_cpu_pct": 0.0,
                    "samples": 0,
                }
            acc = thread_acc[key]
            acc["comm"] = curr_info["comm"]
            acc["allowed_cpus"] = curr_info["allowed_cpus"]
            acc["last_processor"] = curr_info["processor"]
            acc["sum_cpu_pct"] = float(acc["sum_cpu_pct"]) + thread_cpu_pct
            acc["peak_cpu_pct"] = max(float(acc["peak_cpu_pct"]), thread_cpu_pct)
            acc["samples"] = int(acc["samples"]) + 1

        prev_threads = curr_threads

    thread_rows: list[dict[str, object]] = []
    for key in sorted(thread_acc):
        acc = thread_acc[key]
        sample_count = int(acc["samples"])
        thread_rows.append(
            {
                "pid": int(acc["pid"]),
                "tid": int(acc["tid"]),
                "comm": str(acc["comm"]),
                "allowed_cpus": str(acc["allowed_cpus"]),
                "last_processor": int(acc["last_processor"]),
                "avg_cpu_pct": float(acc["sum_cpu_pct"]) / sample_count if sample_count else math.nan,
                "peak_cpu_pct": float(acc["peak_cpu_pct"]),
                "samples": sample_count,
            }
        )
    return samples, thread_rows


def summarize_thread_rows(
    thread_rows: list[dict[str, object]],
    role_map: dict[tuple[int, str], str],
) -> list[dict[str, object]]:
    grouped: dict[tuple[int, str, str], dict[str, object]] = {}
    for row in thread_rows:
        pid = int(row["pid"])
        allowed_cpus = str(row["allowed_cpus"])
        role = role_map.get((pid, allowed_cpus), "")
        key = (pid, allowed_cpus, role)
        if key not in grouped:
            grouped[key] = {
                "pid": pid,
                "allowed_cpus": allowed_cpus,
                "role": role,
                "avg_cpu_pct": 0.0,
                "peak_cpu_pct": 0.0,
                "thread_count": 0,
                "threads": [],
            }
        acc = grouped[key]
        acc["avg_cpu_pct"] = float(acc["avg_cpu_pct"]) + float(row["avg_cpu_pct"])
        acc["peak_cpu_pct"] = float(acc["peak_cpu_pct"]) + float(row["peak_cpu_pct"])
        acc["thread_count"] = int(acc["thread_count"]) + 1
        acc["threads"].append(f"{row['tid']}:{row['comm']}")

    summary_rows: list[dict[str, object]] = []
    for key in sorted(grouped):
        acc = grouped[key]
        summary_rows.append(
            {
                "pid": acc["pid"],
                "allowed_cpus": acc["allowed_cpus"],
                "role": acc["role"],
                "avg_cpu_pct": acc["avg_cpu_pct"],
                "peak_cpu_pct": acc["peak_cpu_pct"],
                "thread_count": acc["thread_count"],
                "threads": ";".join(acc["threads"]),
            }
        )
    return summary_rows


def safe_stem(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)


def collect_unit_logs(unit_name: str, since_epoch: float) -> bytes:
    since_text = dt.datetime.fromtimestamp(since_epoch).strftime("%Y-%m-%d %H:%M:%S.%f")
    result = subprocess.run(
        ["journalctl", "-u", unit_name, "--since", since_text, "--no-pager", "--output", "cat"],
        capture_output=True,
        check=False,
    )
    return result.stdout


def write_cpu_run_summary(
    run_dir: Path,
    run_id: str,
    sample_rate: float,
    fft_size: int,
    isolated_cpu_spec: str,
    cpu_rows: list[dict[str, object]],
    thread_rows: list[dict[str, object]],
    role_map: dict[tuple[int, str], str],
) -> dict[str, object]:
    """Write the thread and role CSVs and return this run's aggregate metrics."""
    role_rows = summarize_thread_rows(thread_rows, role_map)
    for row in thread_rows:
        row["role"] = role_map.get((int(row["pid"]), str(row["allowed_cpus"])), "")
        row["run_id"] = run_id
    for row in role_rows:
        row["run_id"] = run_id

    write_csv(
        run_dir / "thread_cpu_summary.csv",
        [
            "run_id",
            "pid",
            "tid",
            "comm",
            "allowed_cpus",
            "last_processor",
            "role",
            "avg_cpu_pct",
            "peak_cpu_pct",
            "samples",
        ],
        thread_rows,
    )
    write_csv(
        run_dir / "thread_role_cpu_summary.csv",
        [
            "run_id",
            "pid",
            "allowed_cpus",
            "role",
            "avg_cpu_pct",
            "peak_cpu_pct",
            "thread_count",
            "threads",
        ],
        role_rows,
    )

    role_metrics: dict[str, object] = {}
    for row in role_rows:
        role = str(row.get("role", "")).strip()
        if not role:
            continue
        role_key = safe_stem(role)
        avg_field = f"{role_key}_avg_cpu_pct"
        peak_field = f"{role_key}_peak_cpu_pct"
        role_metrics[avg_field] = row["avg_cpu_pct"]
        role_metrics[peak_field] = row["peak_cpu_pct"]

    return {
        "run_id": run_id,
        "sample_rate": sample_rate,
        "fft_size": fft_size,
        "avg_cpu_pct": mean_of(cpu_rows, "proc_cpu_pct"),
        "peak_cpu_pct": peak_of(cpu_rows, "proc_cpu_pct"),
        "avg_host_cpu_pct": mean_of(cpu_rows, "host_cpu_pct"),
        "peak_host_cpu_pct": peak_of(cpu_rows, "host_cpu_pct"),
        "thread_cpu_summary": str(run_dir / "thread_cpu_summary.csv"),
        "thread_role_cpu_summary": str(run_dir / "thread_role_cpu_summary.csv"),
        "isolated_cpu_spec": isolated_cpu_spec,
        "run_dir": str(run_dir),
        **role_metrics,
    }


def write_cpu_sweep_summary(path: Path, summary_rows: list[dict[str, object]]) -> None:
    base_fields = [
        "run_id",
        "sample_rate",
        "fft_size",
        "avg_cpu_pct",
        "peak_cpu_pct",
        "avg_host_cpu_pct",
        "peak_host_cpu_pct",
        "thread_cpu_summary",
        "thread_role_cpu_summary",
        "isolated_cpu_spec",
        "run_dir",
    ]
    dynamic_fields = {key for row in summary_rows for key in row}.difference(base_fields)
    write_csv(path, base_fields + sorted(dynamic_fields), summary_rows)
