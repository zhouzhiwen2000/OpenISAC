"""Receive plot settings shared by the individual and combined viewers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import yaml

# Same fallback as the BS and UE loaders when pilot_positions is omitted.
DEFAULT_PILOTS = (571, 631, 692, 752, 812, 872, 933, 993, 29, 89, 150, 210, 270, 330, 391, 451)


@dataclass(frozen=True)
class RxConfig:
    size: int
    sample_rate: float | None
    modulation: str
    pilots: tuple[int, ...]
    excluded: tuple[int, ...]
    ports: dict[str, int]


def _excluded_bins(blocks: list[dict] | None, size: int, symbol: int | None) -> tuple[int, ...]:
    if blocks is None:
        return ()
    active: set[int] = set()
    reserved: set[int] = set()
    for block in blocks:
        start, length = int(block["subcarrier_start"]), int(block["subcarrier_count"])
        if start < 0 or length <= 0 or start + length > size:
            raise ValueError("Invalid subcarrier range")
        if symbol is not None:
            first = int(block["symbol_start"])
            if not first <= symbol < first + int(block["symbol_count"]):
                continue
        if block.get("kind", "payload") == "payload":
            active.update(range(start, start + length))
        elif symbol is not None:
            reserved.update(range(start, start + length))
    return tuple(sorted(set(range(size)) - (active - reserved)))


def load_rx_config(path: Path | None, symbol: int | None = None) -> RxConfig | None:
    """Use the selected file, or UE.yaml then BS.yaml in the working directory."""
    if path is None:
        path = next((p for p in (Path("UE.yaml"), Path("BS.yaml")) if p.is_file()), None)
    if path is None:
        return None
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        ofdm = cfg["ofdm_frame"]
        size = int(ofdm["fft_size"])
        if size < 2:
            raise ValueError("Invalid FFT size")
        if symbol is not None and not 0 <= symbol < int(ofdm["num_symbols"]):
            raise ValueError("Symbol outside the frame")
        default_pilots = DEFAULT_PILOTS if size == 1024 else ()
        pilots = tuple(sorted(set(map(int, ofdm.get("pilot_positions", default_pilots)))))
        if any(k < 0 or k >= size for k in pilots):
            raise ValueError("Pilot outside the FFT")
        rate = cfg.get("rf_sampling", {}).get("sample_rate")
        if rate is not None:
            rate = float(rate)
            if not 0 < rate < math.inf:
                raise ValueError("Expected a positive finite sample rate")
        blocks = cfg.get("resource_preview", {}).get("data_resource_blocks")
        network = cfg.get("network_output", {})
        names = ("constellation", "channel", "pdf")
        uplink = (
            any("uplink_" + name + "_port" in network for name in names) or path.stem.split("_")[0] == "BS"
        )
        ports = {}
        for name, default in zip(names, (12356, 12358, 12359) if uplink else (12346, 12348, 12349)):
            ports[name] = int(network.get(name + "_port", network.get("uplink_" + name + "_port", default)))
        scheme = cfg.get("modulation", {}).get("scheme", "QPSK").upper()
        return RxConfig(size, rate, scheme, pilots, _excluded_bins(blocks, size, symbol), ports)
    except (OSError, AttributeError, KeyError, ValueError, TypeError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid RX configuration {path} ({exc})") from exc
