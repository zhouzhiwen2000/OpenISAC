#!/usr/bin/env python3
"""Plan a fixed downlink grid for static or quasi-static link tests.

Use this tool when the channel response stays similar from measurement through
the test. Both live UE channel_port samples and saved captures produce one
frequency allocation for payload subcarriers and comb pilots. The allocation
applies across the configured symbol span. The tool does not schedule individual
OFDM symbols or track fading by changing the grid at runtime.

Merge the printed ofdm_frame.pilot_positions and resource_preview.data_resource_blocks
into both BS and UE YAML files before restarting the two endpoints. Measure again
after a change in propagation path, center frequency, sample rate, or FFT size.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import yaml
import zmq


def read_channel(endpoint: str, fft_size: int, frames: int, timeout: float) -> np.ndarray:
    """Collect a bounded set of single-part complex64 channel vectors."""
    if min(fft_size, frames) <= 0 or not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("FFT size, frame count and timeout must be positive")
    samples = []
    deadline = time.monotonic() + timeout
    with zmq.Context.instance().socket(zmq.SUB) as sub:
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.setsockopt(zmq.LINGER, 0)
        sub.connect(endpoint)
        while len(samples) < frames:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not sub.poll(max(1, int(remaining * 1000)), zmq.POLLIN):
                raise TimeoutError(f"Received {len(samples)}/{frames} UE channel estimates")
            parts = sub.recv_multipart()
            if len(parts) != 1 or len(parts[0]) != fft_size * np.dtype(np.complex64).itemsize:
                raise ValueError("Expected one complex64 vector of fft_size samples on UE channel_port")
            samples.append(np.frombuffer(parts[0], dtype=np.complex64))
    return np.stack(samples)


def plan_grid(
    estimates: np.ndarray,
    *,
    bins: int,
    pilots: int,
    symbols: int,
    dc_guard: int,
    edge_guard: int,
    pilot_placement: str = "uniform",
) -> dict:
    """Rank FFT bins and distribute comb pilots across signed-frequency bands."""
    if estimates.ndim != 2 or not estimates.shape[0] or not np.iscomplexobj(estimates):
        raise ValueError("Expected a nonempty complex array with shape (frames, fft_size)")
    n = estimates.shape[1]
    if n < 10 or n % 2 or not np.isfinite(estimates).all():
        raise ValueError("Expected finite estimates and an even FFT size of at least 10")
    if min(dc_guard, edge_guard) < 0 or min(bins, pilots, symbols) <= 0 or pilots > n:
        raise ValueError("Check guard widths, payload bins, pilot count and frame length")

    # Median across frames rejects isolated bad estimates. A nine-bin moving
    # average avoids splitting a broad, flat passband into isolated tones.
    amplitude = np.median(np.abs(estimates), axis=0)
    score = np.convolve(amplitude, np.ones(9) / 9, mode="same")
    freq = (np.arange(n) + n // 2) % n - n // 2
    excluded = (np.abs(freq) < dc_guard) | (np.abs(freq) > n // 2 - edge_guard)
    score[excluded | (amplitude == 0)] = 0
    if bins > np.count_nonzero(score):
        raise ValueError("Too few usable bins for the requested allocation")

    chosen = np.sort(np.argsort(-score, kind="stable")[:bins])
    if pilot_placement == "payload":
        # A whole frequency band may lie in a deep fade. Divide just the
        # selected carriers into frequency-ordered groups in that case.
        if bins <= pilots:
            raise ValueError("Payload placement requires more allocated bins than pilots")
        candidates = chosen[np.argsort(freq[chosen])]
    elif pilot_placement == "uniform":
        candidates = np.argsort(freq)
    else:
        raise ValueError("Unknown pilot placement")

    positions = []
    for band in np.array_split(candidates, pilots):
        best = int(band[np.argmax(score[band])])
        if score[best] == 0:
            raise ValueError("Empty pilot band. Reduce the pilot count or guard widths")
        positions.append(best)

    if np.isin(chosen, positions).all():
        raise ValueError("All requested payload bins are occupied by pilots")
    groups = np.split(chosen, np.flatnonzero(np.diff(chosen) != 1) + 1)
    blocks = [
        {
            "kind": "payload",
            "symbol_start": 0,
            "symbol_count": symbols,
            "subcarrier_start": int(group[0]),
            "subcarrier_count": len(group),
        }
        for group in groups
    ]
    return {
        "ofdm_frame": {"pilot_positions": positions},
        "resource_preview": {"data_resource_blocks": blocks},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--endpoint", help="UE channel_port, e.g. tcp://127.0.0.1:12348")
    source.add_argument(
        "--captures", nargs="+", type=Path, help="Complex .npy files, one or more FFT vectors each"
    )
    parser.add_argument("--fft-size", type=int, default=1024)
    parser.add_argument("--symbols", type=int, default=100, help="ofdm_frame.num_symbols")
    parser.add_argument(
        "--bins", type=int, required=True, help="Payload allocation width before pilot removal"
    )
    parser.add_argument("--pilots", type=int, default=16)
    parser.add_argument(
        "--pilot-placement",
        choices=("uniform", "payload"),
        default="uniform",
        help="Group the whole spectrum (uniform) or only selected carriers (payload) in frequency order",
    )
    parser.add_argument("--dc-guard", type=int, default=8, help="Minimum absolute signed FFT index")
    parser.add_argument("--edge-guard", type=int, default=24, help="Minimum bin distance from Nyquist")
    parser.add_argument("--frames", type=int, default=16, help="Live channel vectors to collect")
    parser.add_argument("--timeout", type=float, default=10, help="Live collection deadline in seconds")
    args = parser.parse_args()
    try:
        if args.captures:
            vectors = [np.atleast_2d(np.load(path, allow_pickle=False)) for path in args.captures]
            if any(v.ndim != 2 or v.shape[1] != args.fft_size for v in vectors):
                raise ValueError("Capture dimensions do not match --fft-size")
            estimates = np.concatenate(vectors)
        else:
            estimates = read_channel(args.endpoint, args.fft_size, args.frames, args.timeout)
        grid = plan_grid(
            estimates,
            bins=args.bins,
            pilots=args.pilots,
            symbols=args.symbols,
            dc_guard=args.dc_guard,
            edge_guard=args.edge_guard,
            pilot_placement=args.pilot_placement,
        )
    except (OSError, ValueError, zmq.ZMQError) as error:
        parser.error(str(error))
    print(yaml.safe_dump(grid, sort_keys=False), end="")


if __name__ == "__main__":
    main()
