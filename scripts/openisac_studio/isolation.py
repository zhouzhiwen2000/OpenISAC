"""CPU isolation models and read-only planning shared by CLI and Studio."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import yaml

from .threads import ThreadBinding, thread_layout


@dataclass(frozen=True)
class CoreAssignment:
    core: int
    role: str
    source: str


@dataclass
class NicIrqPlan:
    mode: str = "off"  # off | isolate
    isolated_cpus: list[int] = field(default_factory=list)
    irq_cpus: list[int] = field(default_factory=list)
    excluded_cpus: list[int] = field(default_factory=list)
    interfaces: list[str] = field(default_factory=list)
    original_combined: dict[str, int] = field(default_factory=dict)
    # One-shot CLI override. Do not persist it in the saved isolation policy.
    combined_queues: int | None = None
    irqbalance_stopped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "isolated_cpus": list(self.isolated_cpus),
            "irq_cpus": list(self.irq_cpus),
            "excluded_cpus": list(self.excluded_cpus),
            "interfaces": list(self.interfaces),
            "original_combined": dict(self.original_combined),
            "irqbalance_stopped": bool(self.irqbalance_stopped),
        }


@dataclass
class IsolationPlan:
    reserved: list[int] = field(default_factory=list)
    system: list[int] = field(default_factory=list)
    process: list[int] = field(default_factory=list)
    smt_siblings_isolated: bool = False
    smt_sibling_cpus: list[int] = field(default_factory=list)
    assignments: list[CoreAssignment] = field(default_factory=list)
    yaml_files: list[str] = field(default_factory=list)
    mode: str = "yaml"
    nic_irq: NicIrqPlan = field(default_factory=NicIrqPlan)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "reserved_cpus": list(self.reserved),
            "system_cpus": list(self.system),
            "process_cpus": list(self.process),
            "smt_siblings_isolated": bool(self.smt_siblings_isolated),
            "smt_sibling_cpus": list(self.smt_sibling_cpus),
            "yaml_files": list(self.yaml_files),
            "nic_irq": self.nic_irq.to_dict(),
            "assignments": [{"core": a.core, "role": a.role, "source": a.source} for a in self.assignments],
        }


def total_cpu_count() -> int:
    try:
        out = subprocess.check_output(["nproc", "--all"], text=True).strip()
        return max(1, int(out))
    except Exception:
        return max(1, os.cpu_count() or 1)


def all_cpu_ids(total: int | None = None) -> list[int]:
    if total is not None:
        return list(range(total))
    try:
        online = parse_cpu_list_text(Path("/sys/devices/system/cpu/online").read_text())
        if online:
            return online
    except (OSError, ValueError):
        pass
    return list(range(total_cpu_count()))


def format_cpu_list(cpus: Sequence[int]) -> str:
    """Compact CPU list: contiguous runs become ranges (e.g. 0-3,5,8-10)."""
    if not cpus:
        return ""
    ordered = sorted({int(c) for c in cpus})
    parts: list[str] = []
    start = prev = ordered[0]
    for cpu in ordered[1:]:
        if cpu == prev + 1:
            prev = cpu
            continue
        parts.append(f"{start}-{prev}" if start != prev else f"{start}")
        start = prev = cpu
    parts.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ",".join(parts)


def parse_cpu_spec(spec: str, max_cpu: int) -> list[int]:
    """Parse ``4``, ``0-3``, ``0,2,4-6`` style CPU specs."""
    spec = spec.strip()
    if not spec:
        return []
    # Plain integer → first N cores
    if re.fullmatch(r"\d+", spec):
        count = int(spec)
        if count <= 0:
            return []
        if count >= max_cpu + 1:
            count = max_cpu  # leave at least one system core when possible
            if count < 0:
                count = 0
        return list(range(count))

    selected: set[int] = set()
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if re.fullmatch(r"\d+-\d+", token):
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                lo, hi = hi, lo
            if hi > max_cpu:
                print(f"Warning: ignoring CPUs above {max_cpu} in {token}.", file=sys.stderr)
            selected.update(range(lo, min(hi, max_cpu) + 1))
        elif re.fullmatch(r"\d+", token):
            cpu = int(token)
            if 0 <= cpu <= max_cpu:
                selected.add(cpu)
            else:
                print(f"Warning: CPU {cpu} exceeds max CPU {max_cpu}, ignoring.", file=sys.stderr)
        else:
            raise ValueError(f"Unrecognized CPU token '{token}' in '{spec}'")
    return sorted(selected)


def complement_cpus(reserved: Sequence[int], total: int | None = None) -> list[int]:
    all_ids = set(all_cpu_ids(total))
    return sorted(all_ids - {int(c) for c in reserved})


def parse_cpu_list_text(spec: str, *, max_cpu: int | None = None) -> list[int]:
    """Parse a Linux cpulist where a plain integer is a CPU id, not a count."""
    selected: set[int] = set()
    for token in spec.strip().split(","):
        token = token.strip()
        if not token:
            continue
        if not re.fullmatch(r"\d+(?:-\d+)?", token):
            raise ValueError(f"Invalid Linux CPU-list token {token!r} in {spec!r}")
        ids = [int(value) for value in token.split("-")]
        if max_cpu is not None and max(ids) > max_cpu:
            raise ValueError(f"CPU {max(ids)} exceeds the highest online CPU {max_cpu}.")
        selected.update(range(min(ids), max(ids) + 1))
    return sorted(selected)


def _cpu_section(data: dict[str, Any]) -> dict[str, Any]:
    section = data.get("cpu_cores")
    if isinstance(section, dict):
        return section
    return data


def detect_side(path: Path | None, data: dict[str, Any]) -> str:
    if path is not None:
        name = path.name.upper()
        stem = path.stem.upper()
        if stem == "UE" or stem.startswith("UE_") or stem.endswith("_UE") or "UE_" in stem:
            return "ue"
        if stem == "BS" or stem.startswith("BS_") or stem.endswith("_BS") or "BS_" in stem:
            return "bs"
        if "CUDAUE" in name or name.startswith("UE"):
            return "ue"
        if "CUDABS" in name or name.startswith("BS"):
            return "bs"

    cpu = _cpu_section(data)
    if "demod_worker_cpu_cores" in cpu or "ldpc_worker_cpu_cores" in cpu:
        return "ue"
    ofdm = data.get("ofdm_frame")
    if isinstance(ofdm, dict):
        if "cuda_demod_pipeline_slots" in ofdm:
            return "ue"
        if "cuda_mod_pipeline_slots" in ofdm:
            return "bs"
    # Flattened web-editor keys
    if "demod_worker_cpu_cores" in data or "cuda_demod_pipeline_slots" in data:
        return "ue"
    return "bs"


def critical_assignments(threads: Sequence[ThreadBinding], source: str) -> list[CoreAssignment]:
    suffixes = {"radio_rx": " (USRP RX)", "radio_tx": " (USRP TX)", "sensing_rx": " (USRP RX)"}
    return [
        CoreAssignment(t.core, t.role + suffixes.get(t.module, ""), source)
        for t in threads
        if t.critical and t.core >= 0
    ]


def extract_critical_assignments(
    data: dict[str, Any], *, side: str, source: str = "config"
) -> list[CoreAssignment]:
    return critical_assignments(thread_layout(data, side=side), source)


def extract_critical_cores(
    data: dict[str, Any],
    *,
    side: str,
    source: str = "config",
) -> list[int]:
    return sorted({a.core for a in extract_critical_assignments(data, side=side, source=source)})


def load_yaml_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    return data


BS_YAML_NAMES = ("BS.yaml", "CUDABS.yaml")
UE_YAML_NAMES = ("UE.yaml", "CUDAUE.yaml")


def default_yaml_candidates(
    cwd: Path | None = None,
    *,
    role: str = "both",
) -> list[Path]:
    """Locate runtime YAML files in *cwd* for the selected machine role."""
    base = cwd or Path.cwd()
    role = normalize_machine_role(role)
    names: list[str] = []
    if role in {"bs", "both"}:
        names.extend(BS_YAML_NAMES)
    if role in {"ue", "both"}:
        names.extend(UE_YAML_NAMES)

    found: list[Path] = []
    seen: set[Path] = set()
    for name in names:
        path = (base / name).resolve()
        if path.is_file() and path not in seen:
            found.append(path)
            seen.add(path)
    return found


def normalize_machine_role(role: str) -> str:
    key = role.strip().lower().replace(" ", "")
    aliases = {
        "1": "bs",
        "bs": "bs",
        "b": "bs",
        "bs-only": "bs",
        "bsonly": "bs",
        "2": "ue",
        "ue": "ue",
        "u": "ue",
        "ue-only": "ue",
        "ueonly": "ue",
        "3": "both",
        "both": "both",
        "all": "both",
        "bs+ue": "both",
        "bsue": "both",
        "duo": "both",
    }
    if key not in aliases:
        raise ValueError(f"Unknown machine role {role!r}. Use bs | ue | both (or 1/2/3).")
    return aliases[key]


def resolve_role_yaml_paths(
    role: str,
    cwd: Path | None = None,
    *,
    explicit_yaml: Sequence[Path] | None = None,
) -> list[Path]:
    if explicit_yaml:
        paths = []
        for p in explicit_yaml:
            path = p if p.is_absolute() else (cwd or Path.cwd()) / p
            paths.append(path.resolve())
        return paths

    candidates = default_yaml_candidates(cwd, role=role)
    if candidates:
        return candidates

    role = normalize_machine_role(role)
    wanted = []
    if role in {"bs", "both"}:
        wanted.append("BS.yaml")
    if role in {"ue", "both"}:
        wanted.append("UE.yaml")
    raise RuntimeError(
        f"No YAML found in {(cwd or Path.cwd())} for role={role}.\n"
        f"Expected one of: {', '.join(wanted)} (or CUDABS.yaml / CUDAUE.yaml).\n"
        "Copy a preset into the working directory, e.g.:\n"
        "  cp ../config/BS_X310.yaml BS.yaml\n"
        "  cp ../config/UE_X310.yaml UE.yaml\n"
        "Or pass --yaml /path/to/file.yaml ..."
    )


def plan_from_yaml_files(
    yaml_paths: Sequence[Path],
    *,
    total: int | None = None,
    side_override: str | None = None,
    role: str | None = None,
) -> IsolationPlan:
    available = all_cpu_ids(total)
    assignments: list[CoreAssignment] = []
    used_files: list[str] = []

    for path in yaml_paths:
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"YAML not found: {path}")
        data = load_yaml_file(path)
        if side_override in {"bs", "ue"}:
            side = side_override
        else:
            side = detect_side(path, data)
        file_assignments = extract_critical_assignments(data, side=side, source=str(path))
        if not file_assignments:
            print(
                f"Warning: no critical CPU cores found in {path} (side={side}).",
                file=sys.stderr,
            )
        assignments.extend(file_assignments)
        used_files.append(str(path))

    reserved = sorted({a.core for a in assignments if a.core in available})
    out_of_range = sorted({a.core for a in assignments if a.core not in available})
    for core in out_of_range:
        print(
            f"Warning: configured core {core} is outside {format_cpu_list(available)}, ignoring.",
            file=sys.stderr,
        )

    if not reserved:
        raise RuntimeError(
            "No sensitive CPU cores could be derived from the given YAML files. "
            "Set main_cpu_core and USRP TX/RX cores (downlink/uplink sample roles; "
            "optional BS sensing rx_cpu_core) to non-negative values, "
            "or pass an explicit CPU set (e.g. 4 or 0,2,4)."
        )

    system = sorted(set(available) - set(reserved))
    if not system:
        raise RuntimeError(
            f"Reserving cores {format_cpu_list(reserved)} leaves no CPUs for system slices. "
            "Reduce the critical core set so at least one core remains for the OS."
        )

    mode = "yaml"
    if role:
        mode = f"yaml:{normalize_machine_role(role)}"

    return IsolationPlan(
        reserved=reserved,
        system=system,
        process=available,
        assignments=assignments,
        yaml_files=used_files,
        mode=mode,
    )


def plan_from_manual_spec(spec: str, *, total: int | None = None) -> IsolationPlan:
    available = all_cpu_ids(total)
    if spec.strip().isdigit():
        reserved = available[: min(int(spec), len(available) - 1)]
    else:
        reserved = [cpu for cpu in parse_cpu_spec(spec, max(available, default=-1)) if cpu in available]
    if not reserved:
        raise RuntimeError(f"Manual CPU spec '{spec}' selected no valid CPUs.")
    # If user asked for all cores as app, leave at least nothing for system is bad
    system = sorted(set(available) - set(reserved))
    if not system:
        # Match old bash behavior for "reserve almost all": shrink reserved by last core
        if len(reserved) > 1:
            reserved = reserved[:-1]
            system = sorted(set(available) - set(reserved))
        else:
            raise RuntimeError("Manual spec leaves no system CPUs. Keep at least one core for the OS.")
    assignments = [CoreAssignment(core=c, role="manual", source=f"spec:{spec}") for c in reserved]
    return IsolationPlan(
        reserved=reserved,
        system=system,
        process=available,
        assignments=assignments,
        yaml_files=[],
        mode="manual",
    )


def explicit_cpu_spec(spec: str) -> str:
    """Pass one CPU id through the legacy CLI where a bare number means a count."""
    return f"{spec}-{spec}" if spec.isdigit() else spec


def isolation_cli_spec(plan: dict[str, Any]) -> str:
    """Reject plans that the manual CLI would silently trim before applying."""
    isolated = plan["isolated_cpus"]
    if not isolated:
        raise RuntimeError("No CPUs to isolate. Configure critical YAML cores or override the isolate list.")
    if not set(isolated).issubset(plan["process_cpus"]):
        raise RuntimeError("The isolation plan includes offline CPUs.")
    if not plan["system_cpus"]:
        raise RuntimeError("Keep at least one CPU for the operating system.")
    return explicit_cpu_spec(format_cpu_list(isolated))


def build_cpu_plan(
    data: dict[str, Any],
    side: str = "bs",
    *,
    backend: str = "cpu",
    peer_data: dict[str, Any] | None = None,
    peer_backend: str = "cpu",
    isolate_enabled: bool = True,
    override_isolate_spec: str | None = None,
) -> dict[str, Any]:
    """Preview a host reservation and the active bindings of the selected process."""
    side = side.lower()
    threads = thread_layout(data, side=side, backend=backend)
    bound = sorted({t.core for t in threads if t.core >= 0})
    sources = [side]
    if peer_data is not None:
        peer_side = "ue" if side == "bs" else "bs"
        sources.append(peer_side)
        threads.extend(thread_layout(peer_data, side=peer_side, backend=peer_backend))
    assignments = critical_assignments(threads, "config")
    critical = sorted({a.core for a in assignments})
    online = all_cpu_ids()
    override = (override_isolate_spec or "").strip()
    isolated = critical
    if override:
        # Web overrides are always explicit Linux CPU lists, even for one CPU.
        isolated = parse_cpu_list_text(override, max_cpu=max(online, default=-1))
        if not isolated or not set(isolated).issubset(online):
            raise ValueError(f"Choose online CPUs from {format_cpu_list(online)}.")
    if not isolate_enabled:
        isolated = []
    system = sorted(set(online) - set(isolated))
    return {
        "side": side,
        "backend": backend,
        "isolate_enabled": isolate_enabled,
        "isolate_both": peer_data is not None,
        "isolate_sources": sources,
        "override_active": bool(override),
        "host_cpu_count": len(online),
        "host_cpu_spec": format_cpu_list(online),
        "isolated_cpus": isolated,
        "isolated_cpu_spec": format_cpu_list(isolated),
        "default_isolated_cpus": critical,
        "default_isolated_cpu_spec": format_cpu_list(critical),
        "bound_cpus": bound,
        "bound_cpu_spec": format_cpu_list(bound),
        "system_cpus": system,
        "system_cpu_spec": format_cpu_list(system),
        "process_cpus": online,
        "process_cpu_spec": format_cpu_list(online),
        "assignments": [asdict(a) for a in assignments],
        "threads": [asdict(t) for t in threads],
    }
