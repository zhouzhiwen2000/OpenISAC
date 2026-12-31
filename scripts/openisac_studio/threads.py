"""Thread roles and affinity sources shared by the editor and the isolation CLI.

Match ConfigLoader, ThreadRuntime and the BS/UE thread entry points. A role
describes a scheduling unit, even when several processing stages run on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ThreadBinding:
    role: str
    module: str
    required_rt: int
    core: int
    # Actual YAML location, including modulo/legacy aliases. None means the
    # runtime offers no binding control. An unbound editable thread has core -1.
    yaml_path: str | None
    channels: tuple[int, ...] = ()

    @property
    def critical(self) -> bool:
        return self.required_rt == 3 or self.module == "main"


def _value(data: dict[str, Any], section: str, key: str, default: Any) -> Any:
    """Read both sectioned YAML and editor data (including split uplink fields)."""
    qualified = f"{section}.{key}"
    if qualified in data:
        return data[qualified]
    fields = data.get(section)
    if isinstance(fields, dict) and key in fields:
        return fields[key]
    return data.get(key, default)


def _flag(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "on", "yes"}


def tdd_window(data: dict[str, Any]) -> tuple[int, int, int]:
    """Return the start, end of guard and exclusive end of the clamped TDD window."""
    if (
        not _flag(_value(data, "uplink", "enabled", False))
        or str(_value(data, "uplink", "duplex_mode", "tdd")).strip().lower() != "tdd"
    ):
        return 0, 0, 0
    symbols = int(_value(data, "ofdm_frame", "num_symbols", 100))
    start = int(_value(data, "uplink", "symbol_start", 90))
    count = int(_value(data, "uplink", "symbol_count", 10))
    guard = int(_value(data, "uplink", "guard_symbols", 1))
    if min(start, count, guard) < 0:
        raise ValueError("TDD symbol indices and counts must be nonnegative.")
    end = min(symbols, start + count)
    if end <= start:
        return 0, 0, 0
    return start, min(end, start + guard), end


def uplink_active(data: dict[str, Any]) -> bool:
    """FrameLayout.hpp requires sync and at least one data symbol after the guard."""
    if str(_value(data, "uplink", "duplex_mode", "tdd")).strip().lower() == "fdd":
        return (
            _flag(_value(data, "uplink", "enabled", False))
            and int(_value(data, "ofdm_frame", "num_symbols", 100)) >= 2
        )
    _, guard_end, end = tdd_window(data)
    return end - guard_end >= 2


def _core(value: Any) -> int:
    if value in (None, ""):
        return -1
    if isinstance(value, (bool, float)):
        raise ValueError(f"Expected an integer CPU index, got {value!r}")
    return max(-1, int(value))


def _cores(data: dict[str, Any], key: str) -> list[int]:
    values = _value(data, "cpu_cores", key, [])
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"cpu_cores.{key} must be an array")
    return [_core(value) for value in values]


def _sensing_bindings(data: dict[str, Any]) -> list[ThreadBinding]:
    channels = _value(data, "sensing", "rx_channels", data.get("sensing_rx_channels"))
    count = int(_value(data, "sensing", "rx_channel_count", 1 if channels is None else len(channels)))
    if count == 0:
        return []
    if channels is None:
        channels = []
    if not isinstance(channels, list) or not all(isinstance(ch, dict) for ch in channels):
        raise ValueError("sensing.rx_channels must be an array of mappings")
    joint = _flag(_value(data, "sensing", "joint_rx", False))
    fallback = _value(data, "sensing", "rx_device_args", "") or _value(
        data, "radio_device", "device_args", ""
    )
    groups: dict[str | int, list[int]] = {}
    processing: list[ThreadBinding] = []
    # ConfigDefaults.hpp extends short lists by copying channel zero.
    base = channels[0] if channels else {}
    for i in range(count):
        ch = channels[i] if i < len(channels) else base
        device = ch.get("device_args") or fallback
        groups.setdefault(device if joint else i, []).append(i)
        processing.append(
            ThreadBinding(
                f"bs.sensing_process[{i}]",
                "sensing",
                1,
                _core(ch.get("processing_cpu_core")),
                f"sensing.rx_channels[{i}].processing_cpu_core",
                (i,),
            )
        )

    receivers = []
    for indices in groups.values():
        first = indices[0]
        ch = channels[first] if first < len(channels) else base
        receivers.append(
            ThreadBinding(
                f"bs.sensing_rx[{first}]",
                "sensing_rx",
                3,
                _core(ch.get("rx_cpu_core")),
                f"sensing.rx_channels[{first}].rx_cpu_core",
                tuple(indices),
            )
        )
    return receivers + processing


# Ordered by the hints passed to ThreadRuntime.hpp, not by pipeline order.
_BS_DOWNLINK = (
    ("tx_proc", "radio_tx", 3),
    ("modulation", "ofdm_mod", 2),
    ("ldpc_encode", "ldpc_encode", 1),
    ("udp_recv", "udp_input", 0),
)
_BS_UPLINK = (
    ("rx_ingest", "radio_rx", 3),
    ("signal", "ofdm_demod", 2),
    ("decode", "ldpc_decode", 1),
)
_UE_DOWNLINK = (
    ("rx_proc", "radio_rx", 3),
    ("process_proc", "ofdm_demod", 2),
    ("bit_processing_proc", "ldpc_decode", 2),
)
_UE_UPLINK = (
    ("tx_encode", "ldpc_encode", 1),
    ("tx_mod", "ofdm_mod", 2),
    ("tx_send", "radio_tx", 3),
    ("udp_recv", "udp_input", 0),
)


def thread_layout(data: dict[str, Any], *, side: str, backend: str = "cpu") -> list[ThreadBinding]:
    """Return active, configurable roles and the GPU UE's non-bindable LDPC worker."""
    side, backend = side.lower().strip(), backend.lower().strip()
    if side not in {"bs", "ue"} or backend not in {"cpu", "cuda"}:
        raise ValueError(f"Unknown role or compute backend: {side}/{backend}")
    threads: list[ThreadBinding] = []

    def add_vector(key: str, roles: tuple[tuple[str, str, int], ...], *, wrap: bool = True) -> None:
        cores = _cores(data, key)
        for i, (role, module, rt) in enumerate(roles):
            index = i % len(cores) if wrap and cores else i
            core = cores[index] if index < len(cores) else -1
            threads.append(
                ThreadBinding(
                    f"{side}.{role}",
                    module,
                    rt,
                    core,
                    f"cpu_cores.{key}[{index}]",
                )
            )

    if side == "bs":
        internal_prbs = (
            backend == "cpu"
            and _flag(_value(data, "measurement", "measurement_enable", False))
            and (_value(data, "measurement", "measurement_mode", "") or "internal_prbs") == "internal_prbs"
        )
        add_vector("downlink_cpu_cores", _BS_DOWNLINK[:-1] if internal_prbs else _BS_DOWNLINK)
        if uplink_active(data):
            add_vector("uplink_cpu_cores", _BS_UPLINK)
        threads.extend(_sensing_bindings(data))
    else:
        downlink = _cores(data, "downlink_cpu_cores")
        demod = _cores(data, "demod_worker_cpu_cores")
        if len(downlink) > 3 and demod:
            raise ValueError("Move UE demod workers out of cpu_cores.downlink_cpu_cores[3:]")
        add_vector("downlink_cpu_cores", _UE_DOWNLINK if backend == "cpu" else _UE_DOWNLINK[:2], wrap=False)
        if uplink_active(data):
            add_vector("uplink_cpu_cores", _UE_UPLINK)
        if backend == "cpu":
            for worker in ("demod", "ldpc"):
                key = f"{worker}_worker_cpu_cores"
                cores = demod if worker == "demod" else _cores(data, key)
                offset = 0
                if worker == "demod" and len(downlink) > 3:
                    key, cores, offset = "downlink_cpu_cores", downlink[3:], 3
                for i, core in enumerate(cores or [-1]):
                    threads.append(
                        ThreadBinding(
                            f"ue.{worker}_worker[{i}]",
                            f"{worker}_worker",
                            1,
                            core,
                            f"cpu_cores.{key}[{i + offset}]",
                        )
                    )
            if _flag(_value(data, "sensing", "bi_enabled", True)):
                add_vector("sensing_cpu_cores", (("sensing_process_proc", "sensing", 1),))
        elif str(_value(data, "cuda", "cuda_ldpc_decoder_backend", "gpu")).lower() != "cpu":
            threads.append(ThreadBinding("ue.ldpc_worker[0]", "ldpc_worker", 1, -1, None))

    main = _core(_value(data, "cpu_cores", "main_cpu_core", -1))
    threads.append(ThreadBinding(f"{side}.main", "main", 2, main, "cpu_cores.main_cpu_core"))
    return threads
