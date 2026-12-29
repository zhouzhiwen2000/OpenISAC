"""Adapt paired BS and UE range-Doppler and metadata packets to the shared viewer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft

from sensing_runtime_protocol import (
    FLAG_BISTATIC,
    DecodedSensingMetadata,
    ViewerRuntimeParams,
    decode_aggregate_sensing_metadata_payload,
    decode_aggregate_sensing_payload,
    decode_sensing_metadata_payload,
    decode_sensing_payload,
)


@dataclass(frozen=True)
class BackendBundle:
    params: ViewerRuntimeParams
    frames: dict[int, np.ndarray]
    metadata: dict[int, DecodedSensingMetadata]


def decode_bundle(payload, sidecar, params, *, frame_id_hint=0):
    """Keep the wire geometry and the corresponding metadata in the same queue item."""
    if not params.is_dense_range_doppler():
        raise ValueError("Expected backend RD output.")
    if params.flags & FLAG_BISTATIC:
        if params.aggregated_stream() or (params.metadata_sidecar() and not sidecar):
            raise ValueError("Expected a single UE RD matrix and its metadata")
        # A dense UE matrix has no header. The accompanying SMD1 packet owns
        # the 64-bit symbol index, including when a subscriber joins mid-run.
        meta = decode_sensing_metadata_payload(sidecar) if sidecar else None
        symbol = meta.frame_id if meta is not None else frame_id_hint
        frame = decode_sensing_payload(symbol, payload, params)
        return symbol, BackendBundle(params, {0: frame.matrix}, {0: meta} if meta is not None else {})
    symbol, entries = decode_aggregate_sensing_payload(0, payload, params)
    frames = {i: frame.matrix for i, frame in entries}
    metadata = {}
    if sidecar:
        stamp, items = decode_aggregate_sensing_metadata_payload(sidecar)
        metadata = dict(items)
        if (
            stamp != symbol
            or frames.keys() != metadata.keys()
            or any(m.frame_id != symbol for m in metadata.values())
        ):
            raise ValueError("RD and metadata channel or symbol mismatch")
    elif params.metadata_sidecar():
        raise ValueError("Missing backend sensing metadata")
    return symbol, BackendBundle(params, frames, metadata)


def fft_geometry(params, requested):
    """Zero means native. Only complete axes can be reconstructed from complex RD."""
    r, d = requested
    if r < 0 or d < 0:
        raise ValueError("Use positive FFT lengths or 0 for native")
    if (r and r != params.range_fft_size and params.wire_cols != params.range_fft_size) or (
        d and d != params.doppler_fft_size and params.wire_rows != params.doppler_fft_size
    ):
        raise ValueError("A cropped backend axis requires its native FFT length")
    r, d = r or params.range_fft_size, d or params.doppler_fft_size
    if r < params.range_fft_size or d < params.doppler_fft_size:
        raise ValueError("FFT lengths must cover the backend grid")
    if (r, d) != (params.range_fft_size, params.doppler_fft_size) and r * d > 4194304:
        raise ValueError("Viewer FFT grid exceeds 4,194,304 cells")
    return r, d


def display_frame(bundle: BackendBundle, symbol, channel, range_bins, doppler_bins, requested=(0, 0)):
    """Reconstruct full complex axes before padding. Backend detections stay on their native grid."""
    params = bundle.params
    raw = bundle.frames[channel]
    meta = bundle.metadata.get(channel)
    try:
        nr, nd = fft_geometry(params, requested)
    except ValueError:
        # A reconnect may supply a different grid. Never interrupt native display.
        nr, nd = params.range_fft_size, params.doppler_fft_size
    sr, sd = nr / params.range_fft_size, nd / params.doppler_fft_size
    grid = raw
    if sr != 1:
        # Range uses an unnormalised inverse transform with trailing zero padding.
        grid = fft.ifft(fft.fft(grid, axis=1, norm="forward"), n=nr, axis=1, norm="forward")
    width = min(grid.shape[1], max(1, range_bins))
    grid = grid[:, :width]
    if sd != 1:
        grid = fft.fft(fft.ifft(grid, axis=0), n=nd, axis=0)
    rows = grid.shape[0]
    height = min(rows, max(1, doppler_bins))
    top = rows // 2 - height // 2
    rd = np.fft.fftshift(grid, axes=0)[top : top + height]
    points = np.empty((0, 2), dtype=np.int32)
    clusters = []
    if meta:

        def doppler(index):
            return (index - raw.shape[0] // 2) * sd + height // 2

        if meta.cfar_points.size:
            points = np.rint(
                np.column_stack((doppler(meta.cfar_points[:, 0]), meta.cfar_points[:, 1] * sr))
            ).astype(np.int32)
            points = points[(points >= 0).all(axis=1) & (points < (height, width)).all(axis=1)]
        for cluster in meta.target_clusters:
            d = round(doppler(cluster["peak_doppler_idx"]))
            r = round(cluster["peak_range_idx"] * sr)
            if 0 <= d < height and 0 <= r < width:
                clusters.append(
                    dict(
                        cluster,
                        peak_doppler_idx=d,
                        peak_range_idx=r,
                        centroid_doppler_idx=doppler(cluster["centroid_doppler_idx"]),
                        centroid_range_idx=cluster["centroid_range_idx"] * sr,
                    )
                )
    result = dict(
        ch_id=channel,
        frame_id=symbol,
        raw=raw,
        rd_complex=rd,
        rd=20.0 * np.log10(np.abs(rd) + 1e-12),
        source_doppler_rows=rows,
        display_doppler_bins=height,
        display_downsample=1,
        display_range_downsample=1,
        viewer_params=params,
        range_fft_size=nr,
        doppler_fft_size=nd,
        cfar_points=points,
        cfar_hits=meta.cfar_hits if meta else 0,
        cfar_shown_hits=len(points),
        cfar_stats=meta.cfar_stats if meta else {},
        target_clusters=clusters,
        detector_mode="backend_os_cfar",
        detector_summary={"mode": "Backend OS-CFAR"},
    )
    if params.flags & FLAG_BISTATIC and meta is not None:
        result.update(md=meta.md_spectrum, md_extent=meta.md_extent)
    return result


# Wire units follow register_rd_commands. Validate the complete edit before sending.
CFAR_FIELDS = (
    ("train_d", b"CFTD", 1),
    ("train_r", b"CFTR", 1),
    ("guard_d", b"CFGD", 1),
    ("guard_r", b"CFGR", 1),
    ("alpha", b"CFAL", 100),
    ("min_range", b"CFMR", 1),
    ("dc_excl", b"CFDC", 1),
    ("min_power", b"CFMP", 100),
    ("rank", b"CFRK", 100),
    ("suppress_d", b"CFSD", 1),
    ("suppress_r", b"CFSR", 1),
)


def cfar_commands(fields):
    commands = []
    for key, code, scale in CFAR_FIELDS:
        value = float(fields[key]) if scale == 100 else int(fields[key])
        low, high = (-300, 300) if key in ("alpha", "min_power") else (0, 100 if key == "rank" else 65535)
        if not low <= value <= high:
            raise ValueError(f"{key} must be in [{low}, {high}]")
        commands.append((code, round(value * scale)))
    return commands
