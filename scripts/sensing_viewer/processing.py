from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy import fft as cpu_fft

from sensing_runtime_protocol import ViewerRuntimeParams

from .windows import symmetric_window
from .array_backend import (
    HAVE_NUMBA,
    USE_APPLE_GPU,
    USE_INTEL_GPU,
    USE_NVIDIA_GPU,
    cp,
    mx,
    njit,
    prange,
    stft,
    to_cpu_array,
)
from .config import (
    BUFFER_LENGTH,
    DOPPLER_FFT_SIZE,
    MAX_DOPPLER_BINS,
    MAX_RANGE_BIN,
    MICRO_DOPPLER_STFT_NFFT,
    MICRO_DOPPLER_STFT_NOVERLAP,
    MICRO_DOPPLER_STFT_NPERSEG,
    RANGE_FFT_SIZE,
)


@dataclass(frozen=True)
class ProcessingOptions:
    range_fft_size: int = RANGE_FFT_SIZE
    doppler_fft_size: int = DOPPLER_FFT_SIZE
    display_range_bins: int = MAX_RANGE_BIN
    display_doppler_bins: int = MAX_DOPPLER_BINS
    enable_range_window: bool = True
    enable_doppler_window: bool = True
    simulation: bool = False
    micro_bin: int | None = None
    return_range_time: bool = True
    range_window: str = "auto"
    doppler_window: str = "auto"


def _range_output(full, visible, options):
    """Read the MD gate before cropping the DD view. Preserve full-view API by default."""
    if options.micro_bin is None:
        return visible
    gate = min(max(0, options.micro_bin), full.shape[-1] - 1)
    return full[..., gate : gate + 1]


class RangeDopplerResult(NamedTuple):
    magnitude_db: np.ndarray
    range_time: np.ndarray | None
    rd_complex: np.ndarray


def backend_stream_unsupported(params: ViewerRuntimeParams) -> bool:
    return params.backend_processing() or params.metadata_sidecar()


def hamming_coherent_gain(length):
    length = max(1, int(length))
    cached = _hamming_coherent_gain_cache.get(length)
    if cached is not None:
        return cached
    cached = float(np.mean(np.hamming(length).astype(np.float64, copy=False)))
    _hamming_coherent_gain_cache[length] = cached
    return cached


def _rd_window(length, simulation, kind="auto"):
    if kind == "auto":
        kind = "blackman" if simulation and length > 3 else "hamming"
    return symmetric_window(length, kind)


@lru_cache(maxsize=128)
def get_rd_window_coherent_gain(length, enabled, simulation, kind="auto"):
    return float(np.mean(_rd_window(length, simulation, kind))) if enabled else 1.0


def get_rd_display_amplitude_norm(
    raw_rows,
    raw_cols,
    range_window_active,
    doppler_window_active,
    simulation,
    range_window="auto",
    doppler_window="auto",
):
    raw_rows = max(1, int(raw_rows))
    raw_cols = max(1, int(raw_cols))
    range_window_gain = get_rd_window_coherent_gain(raw_cols, range_window_active, simulation, range_window)
    doppler_window_gain = get_rd_window_coherent_gain(
        raw_rows, doppler_window_active, simulation, doppler_window
    )
    periodogram_norm = np.sqrt(float(raw_rows) * float(raw_cols))
    processing_gain_norm = np.sqrt(float(raw_rows) * float(raw_cols))
    window_gain_norm = range_window_gain * doppler_window_gain
    # Divide by sqrt(M*K): standard periodogram normalization so the noise power stays unchanged.
    # Divide by another sqrt(M*K): remove the coherent processing gain from integrating M symbols and K subcarriers.
    # Finally divide by G_r * G_d: compensate the coherent gain introduced by the range and Doppler windows.
    norm = periodogram_norm * processing_gain_norm * window_gain_norm
    return max(float(norm), 1e-12)


# ====== FFT Processing ======
_range_window_cache = {}
_doppler_window_cache = {}
_hamming_coherent_gain_cache = {}


def get_range_window(length, simulation, kind="auto"):
    length = max(1, int(length))
    cached = _range_window_cache.get((length, simulation, kind))
    if cached is not None:
        return cached
    base = _rd_window(length, simulation, kind).reshape(1, length).astype(np.float32)
    if USE_NVIDIA_GPU or USE_INTEL_GPU:
        cached = cp.array(base, dtype=cp.float32)
    elif USE_APPLE_GPU:
        cached = mx.array(base)
    else:
        cached = base
    _range_window_cache[length, simulation, kind] = cached
    return cached


def get_doppler_window(length, simulation, kind="auto"):
    length = max(1, int(length))
    cached = _doppler_window_cache.get((length, simulation, kind))
    if cached is not None:
        return cached
    base = _rd_window(length, simulation, kind).reshape(length, 1).astype(np.float32)
    if USE_NVIDIA_GPU or USE_INTEL_GPU:
        cached = cp.array(base, dtype=cp.float32)
    elif USE_APPLE_GPU:
        cached = mx.array(base)
    else:
        cached = base
    _doppler_window_cache[length, simulation, kind] = cached
    return cached


if HAVE_NUMBA:

    @njit(parallel=True, fastmath=True)
    def cpu_prep_range_fft(frame_data, window, fft_size, range_fft_size):
        num_symbols = frame_data.shape[0]
        out = np.zeros((num_symbols, range_fft_size), dtype=np.complex64)
        for i in prange(num_symbols):
            for j in range(fft_size):
                out[i, j] = frame_data[i, j] * window[0, j]
        return out

    @njit(parallel=True, fastmath=True)
    def cpu_prep_doppler_fft(range_time, window, num_symbols, doppler_fft_size, range_fft_size):
        out = np.zeros((doppler_fft_size, range_fft_size), dtype=np.complex64)
        for i in prange(num_symbols):
            for j in range(range_fft_size):
                out[i, j] = range_time[i, j] * window[i, 0]
        return out


def process_range_doppler(
    frame_data,
    viewer_params: ViewerRuntimeParams,
    options: ProcessingOptions | None = None,
    *,
    local_clean_disables_windows: bool = False,
) -> RangeDopplerResult:
    opts = options or ProcessingOptions()
    if backend_stream_unsupported(viewer_params):
        raise ValueError("Backend sensing output is not supported in fast sensing viewers")

    if viewer_params.is_dense_range_doppler():
        rd_complex = np.asarray(
            frame_data[: viewer_params.wire_rows, : viewer_params.wire_cols],
            dtype=np.complex64,
        )
        rd_shifted = np.fft.fftshift(rd_complex, axes=0)
        magnitude_db = 20.0 * np.log10(np.abs(rd_shifted) + 1e-12)
        return RangeDopplerResult(
            magnitude_db.astype(np.float32, copy=False), None, rd_shifted.astype(np.complex64, copy=False)
        )

    if not viewer_params.raw_fft_locally_supported():
        raise ValueError(f"Unsupported sensing frame format: {viewer_params.describe()}")

    raw_rows = max(1, int(viewer_params.active_rows))
    raw_cols = max(1, int(viewer_params.active_cols))
    range_fft_size = max(raw_cols, int(opts.range_fft_size))
    doppler_fft_size = max(raw_rows, int(opts.doppler_fft_size))
    raw_frame = np.asarray(frame_data[:raw_rows, :raw_cols], dtype=np.complex64)

    max_view_range_bins = max(1, int(opts.display_range_bins))
    max_view_range_bins = min(max_view_range_bins, range_fft_size)
    range_window_active = opts.enable_range_window and not local_clean_disables_windows
    doppler_window_active = opts.enable_doppler_window and not local_clean_disables_windows
    rd_display_norm = get_rd_display_amplitude_norm(
        raw_rows,
        raw_cols,
        range_window_active,
        doppler_window_active,
        opts.simulation,
        opts.range_window,
        opts.doppler_window,
    )

    if USE_NVIDIA_GPU or USE_INTEL_GPU:
        range_win = (
            get_range_window(raw_cols, opts.simulation, opts.range_window)
            if range_window_active
            else cp.ones((1, raw_cols), dtype=cp.float32)
        )
        doppler_win = (
            get_doppler_window(raw_rows, opts.simulation, opts.doppler_window)
            if doppler_window_active
            else cp.ones((raw_rows, 1), dtype=cp.float32)
        )
        frame_data_gpu = cp.asarray(raw_frame, dtype=cp.complex64)
        windowed_data = frame_data_gpu * range_win

        padded_data = cp.zeros((raw_rows, range_fft_size), dtype=cp.complex64)
        padded_data[:, :raw_cols] = windowed_data
        range_time = cp.fft.ifft(padded_data, axis=1) * range_fft_size

        range_time_view = (
            range_time[:, :max_view_range_bins] if max_view_range_bins < range_fft_size else range_time
        )
        doppler_windowed = range_time_view * doppler_win
        view_width = range_time_view.shape[1]

        padded_doppler = cp.zeros((doppler_fft_size, view_width), dtype=cp.complex64)
        padded_doppler[:raw_rows, :] = doppler_windowed
        doppler_fft = cp.fft.fft(padded_doppler, axis=0)
        doppler_shifted = cp.fft.fftshift(doppler_fft, axes=0)

        magnitude = cp.abs(doppler_shifted) / rd_display_norm
        magnitude_db = 20.0 * cp.log10(magnitude + 1e-12)
        return RangeDopplerResult(
            magnitude_db.astype(cp.float32, copy=False),
            _range_output(range_time, range_time_view, opts).astype(cp.complex64, copy=False)
            if opts.return_range_time
            else None,
            doppler_shifted.astype(cp.complex64, copy=False),
        )

    if USE_APPLE_GPU:
        range_win = (
            get_range_window(raw_cols, opts.simulation, opts.range_window)
            if range_window_active
            else mx.ones((1, raw_cols), dtype=mx.float32)
        )
        doppler_win = (
            get_doppler_window(raw_rows, opts.simulation, opts.doppler_window)
            if doppler_window_active
            else mx.ones((raw_rows, 1), dtype=mx.float32)
        )
        frame_data_gpu = mx.array(raw_frame, dtype=mx.complex64)
        windowed_data = frame_data_gpu * range_win
        range_time = mx.fft.ifft(windowed_data, n=range_fft_size, axis=1) * range_fft_size

        range_time_view = (
            range_time[:, :max_view_range_bins] if max_view_range_bins < range_fft_size else range_time
        )
        doppler_windowed = range_time_view * doppler_win
        doppler_fft = mx.fft.fft(doppler_windowed, n=doppler_fft_size, axis=0)
        doppler_shifted = mx.fft.fftshift(doppler_fft, axes=(0,))

        magnitude = mx.abs(doppler_shifted) / rd_display_norm
        magnitude_db = 20.0 * mx.log10(magnitude + 1e-12)
        return RangeDopplerResult(
            np.array(magnitude_db, copy=False).astype(np.float32, copy=False),
            np.array(_range_output(range_time, range_time_view, opts), copy=False)
            if opts.return_range_time
            else None,
            np.array(doppler_shifted, copy=False).astype(np.complex64, copy=False),
        )

    range_win = (
        get_range_window(raw_cols, opts.simulation, opts.range_window)
        if range_window_active
        else np.ones((1, raw_cols), dtype=np.float32)
    )
    doppler_win = (
        get_doppler_window(raw_rows, opts.simulation, opts.doppler_window)
        if doppler_window_active
        else np.ones((raw_rows, 1), dtype=np.float32)
    )

    if HAVE_NUMBA:
        padded_data = cpu_prep_range_fft(raw_frame, range_win, raw_cols, range_fft_size)
        range_time = cpu_fft.ifft(padded_data, axis=1, norm="forward", overwrite_x=True, workers=2)
        range_time_view = (
            range_time[:, :max_view_range_bins] if max_view_range_bins < range_fft_size else range_time
        )
        view_width = range_time_view.shape[1]

        padded_doppler = cpu_prep_doppler_fft(
            range_time_view, doppler_win, raw_rows, doppler_fft_size, view_width
        )
        doppler_fft = cpu_fft.fft(padded_doppler, axis=0, overwrite_x=True, workers=2)
        doppler_shifted = np.fft.fftshift(doppler_fft, axes=0)
        magnitude_db = 20.0 * np.log10(np.abs(doppler_shifted) / rd_display_norm + 1e-12)
        return RangeDopplerResult(
            magnitude_db.astype(np.float32, copy=False),
            _range_output(range_time, range_time_view, opts) if opts.return_range_time else None,
            doppler_shifted.astype(np.complex64, copy=False),
        )

    windowed_data = raw_frame * range_win
    padded_data = np.zeros((raw_rows, range_fft_size), dtype=np.complex64)
    padded_data[:, :raw_cols] = windowed_data
    range_time = cpu_fft.ifft(padded_data, axis=1, norm="forward", overwrite_x=True, workers=2)

    range_time_view = (
        range_time[:, :max_view_range_bins] if max_view_range_bins < range_fft_size else range_time
    )
    view_width = range_time_view.shape[1]

    doppler_windowed = range_time_view * doppler_win
    padded_doppler = np.zeros((doppler_fft_size, view_width), dtype=np.complex64)
    padded_doppler[:raw_rows, :] = doppler_windowed
    doppler_fft = cpu_fft.fft(padded_doppler, axis=0, overwrite_x=True, workers=2)
    doppler_shifted = np.fft.fftshift(doppler_fft, axes=0)

    magnitude_db = 20.0 * np.log10(np.abs(doppler_shifted) / rd_display_norm + 1e-12)
    return RangeDopplerResult(
        magnitude_db.astype(np.float32, copy=False),
        _range_output(range_time, range_time_view, opts) if opts.return_range_time else None,
        doppler_shifted.astype(np.complex64, copy=False),
    )


def process_range_doppler_batch(
    channel_frames, viewer_params: ViewerRuntimeParams, options: ProcessingOptions | None = None
) -> dict[int, RangeDopplerResult]:
    opts = options or ProcessingOptions()
    if backend_stream_unsupported(viewer_params):
        raise ValueError("Backend sensing output is not supported in fast sensing viewers")

    active_items = [(ch_idx, frame) for ch_idx, frame in channel_frames if frame is not None]
    if not active_items:
        return {}
    if len(active_items) == 1:
        ch_idx, frame = active_items[0]
        return {ch_idx: process_range_doppler(frame, viewer_params, opts)}

    results = {}

    if viewer_params.is_dense_range_doppler():
        wire_rows = max(1, int(viewer_params.wire_rows))
        wire_cols = max(1, int(viewer_params.wire_cols))
        raw_batch = np.stack(
            [np.asarray(frame[:wire_rows, :wire_cols], dtype=np.complex64) for _, frame in active_items],
            axis=0,
        )
        rd_shifted = np.fft.fftshift(raw_batch, axes=1)
        magnitude_db = 20.0 * np.log10(np.abs(rd_shifted) + 1e-12)
        for batch_idx, (ch_idx, _) in enumerate(active_items):
            results[ch_idx] = RangeDopplerResult(
                magnitude_db[batch_idx].astype(np.float32, copy=False),
                None,
                rd_shifted[batch_idx].astype(np.complex64, copy=False),
            )
        return results

    if not viewer_params.raw_fft_locally_supported():
        raise ValueError(f"Unsupported sensing frame format: {viewer_params.describe()}")

    raw_rows = max(1, int(viewer_params.active_rows))
    raw_cols = max(1, int(viewer_params.active_cols))
    range_fft_size = max(raw_cols, int(opts.range_fft_size))
    doppler_fft_size = max(raw_rows, int(opts.doppler_fft_size))

    max_view_range_bins = max(1, int(opts.display_range_bins))
    max_view_range_bins = min(max_view_range_bins, range_fft_size)
    range_window_active = opts.enable_range_window
    doppler_window_active = opts.enable_doppler_window
    rd_display_norm = get_rd_display_amplitude_norm(
        raw_rows,
        raw_cols,
        range_window_active,
        doppler_window_active,
        opts.simulation,
        opts.range_window,
        opts.doppler_window,
    )

    raw_batch = np.stack(
        [np.asarray(frame[:raw_rows, :raw_cols], dtype=np.complex64) for _, frame in active_items],
        axis=0,
    )

    if USE_NVIDIA_GPU or USE_INTEL_GPU:
        range_win = (
            get_range_window(raw_cols, opts.simulation, opts.range_window)
            if range_window_active
            else cp.ones((1, raw_cols), dtype=cp.float32)
        )
        doppler_win = (
            get_doppler_window(raw_rows, opts.simulation, opts.doppler_window)
            if doppler_window_active
            else cp.ones((raw_rows, 1), dtype=cp.float32)
        )
        range_win_3d = cp.reshape(range_win, (1, 1, raw_cols))
        doppler_win_3d = cp.reshape(doppler_win, (1, raw_rows, 1))
        batch_gpu = cp.asarray(raw_batch, dtype=cp.complex64)
        windowed_batch = batch_gpu * range_win_3d

        padded_data = cp.zeros((batch_gpu.shape[0], raw_rows, range_fft_size), dtype=cp.complex64)
        padded_data[:, :, :raw_cols] = windowed_batch
        range_time = cp.fft.ifft(padded_data, axis=2) * range_fft_size
        range_time_view = (
            range_time[:, :, :max_view_range_bins] if max_view_range_bins < range_fft_size else range_time
        )

        padded_doppler = cp.zeros(
            (batch_gpu.shape[0], doppler_fft_size, range_time_view.shape[2]), dtype=cp.complex64
        )
        padded_doppler[:, :raw_rows, :] = range_time_view * doppler_win_3d
        doppler_fft = cp.fft.fft(padded_doppler, axis=1)
        doppler_shifted = cp.fft.fftshift(doppler_fft, axes=1)

        magnitude_db = 20.0 * cp.log10(cp.abs(doppler_shifted) / rd_display_norm + 1e-12)
        for batch_idx, (ch_idx, _) in enumerate(active_items):
            results[ch_idx] = RangeDopplerResult(
                magnitude_db[batch_idx].astype(cp.float32, copy=False),
                _range_output(range_time[batch_idx], range_time_view[batch_idx], opts).astype(
                    cp.complex64, copy=False
                )
                if opts.return_range_time
                else None,
                doppler_shifted[batch_idx].astype(cp.complex64, copy=False),
            )
        return results

    if USE_APPLE_GPU:
        range_win = (
            get_range_window(raw_cols, opts.simulation, opts.range_window)
            if range_window_active
            else mx.ones((1, raw_cols), dtype=mx.float32)
        )
        doppler_win = (
            get_doppler_window(raw_rows, opts.simulation, opts.doppler_window)
            if doppler_window_active
            else mx.ones((raw_rows, 1), dtype=mx.float32)
        )
        range_win_3d = mx.reshape(range_win, (1, 1, raw_cols))
        doppler_win_3d = mx.reshape(doppler_win, (1, raw_rows, 1))
        batch_gpu = mx.array(raw_batch, dtype=mx.complex64)
        windowed_batch = batch_gpu * range_win_3d
        range_time = mx.fft.ifft(windowed_batch, n=range_fft_size, axis=2) * range_fft_size
        range_time_view = (
            range_time[:, :, :max_view_range_bins] if max_view_range_bins < range_fft_size else range_time
        )
        doppler_windowed = range_time_view * doppler_win_3d
        doppler_fft = mx.fft.fft(doppler_windowed, n=doppler_fft_size, axis=1)
        doppler_shifted = mx.fft.fftshift(doppler_fft, axes=(1,))
        magnitude_db = 20.0 * mx.log10(mx.abs(doppler_shifted) / rd_display_norm + 1e-12)
        magnitude_db_cpu = np.asarray(magnitude_db, dtype=np.float32)
        range_time_cpu = (
            np.asarray(_range_output(range_time, range_time_view, opts), dtype=np.complex64)
            if opts.return_range_time
            else None
        )
        doppler_shifted_cpu = np.asarray(doppler_shifted, dtype=np.complex64)
        for batch_idx, (ch_idx, _) in enumerate(active_items):
            results[ch_idx] = RangeDopplerResult(
                magnitude_db_cpu[batch_idx],
                range_time_cpu[batch_idx] if range_time_cpu is not None else None,
                doppler_shifted_cpu[batch_idx],
            )
        return results

    range_win = (
        get_range_window(raw_cols, opts.simulation, opts.range_window)
        if range_window_active
        else np.ones((1, raw_cols), dtype=np.float32)
    )
    doppler_win = (
        get_doppler_window(raw_rows, opts.simulation, opts.doppler_window)
        if doppler_window_active
        else np.ones((raw_rows, 1), dtype=np.float32)
    )
    windowed_batch = raw_batch * range_win.reshape(1, 1, raw_cols)
    padded_data = np.zeros((raw_batch.shape[0], raw_rows, range_fft_size), dtype=np.complex64)
    padded_data[:, :, :raw_cols] = windowed_batch
    range_time = cpu_fft.ifft(padded_data, axis=2, norm="forward", overwrite_x=True, workers=2)
    range_time_view = (
        range_time[:, :, :max_view_range_bins] if max_view_range_bins < range_fft_size else range_time
    )
    padded_doppler = np.zeros(
        (raw_batch.shape[0], doppler_fft_size, range_time_view.shape[2]), dtype=np.complex64
    )
    padded_doppler[:, :raw_rows, :] = range_time_view * doppler_win.reshape(1, raw_rows, 1)
    doppler_fft = cpu_fft.fft(padded_doppler, axis=1, overwrite_x=True, workers=2)
    doppler_shifted = np.fft.fftshift(doppler_fft, axes=1)
    magnitude_db = 20.0 * np.log10(np.abs(doppler_shifted) / rd_display_norm + 1e-12)
    for batch_idx, (ch_idx, _) in enumerate(active_items):
        results[ch_idx] = RangeDopplerResult(
            magnitude_db[batch_idx].astype(np.float32, copy=False),
            _range_output(range_time[batch_idx], range_time_view[batch_idx], opts).astype(
                np.complex64, copy=False
            )
            if opts.return_range_time
            else None,
            doppler_shifted[batch_idx].astype(np.complex64, copy=False),
        )
    return results


def process_doppler_frequency_input(frame_data, viewer_params: ViewerRuntimeParams, opts: ProcessingOptions):
    if backend_stream_unsupported(viewer_params):
        raise ValueError("Backend sensing output is not supported in fast sensing viewers")
    if viewer_params.is_dense_range_doppler():
        return None
    if not viewer_params.raw_fft_locally_supported():
        raise ValueError(f"Unsupported sensing frame format: {viewer_params.describe()}")

    raw_rows = max(1, int(viewer_params.active_rows))
    raw_cols = max(1, int(viewer_params.active_cols))
    doppler_fft_size = max(raw_rows, int(opts.doppler_fft_size))
    raw_frame = np.asarray(frame_data[:raw_rows, :raw_cols], dtype=np.complex64)
    range_window_active = opts.enable_range_window
    doppler_window_active = opts.enable_doppler_window

    if USE_NVIDIA_GPU or USE_INTEL_GPU:
        range_win = (
            get_range_window(raw_cols, opts.simulation, opts.range_window)
            if range_window_active
            else cp.ones((1, raw_cols), dtype=cp.float32)
        )
        doppler_win = (
            get_doppler_window(raw_rows, opts.simulation, opts.doppler_window)
            if doppler_window_active
            else cp.ones((raw_rows, 1), dtype=cp.float32)
        )
        frame_gpu = cp.asarray(raw_frame, dtype=cp.complex64)
        freq_windowed = frame_gpu * range_win
        doppler_input = freq_windowed * doppler_win
        doppler_shifted = cp.fft.fftshift(cp.fft.fft(doppler_input, n=doppler_fft_size, axis=0), axes=0)
        if USE_NVIDIA_GPU:
            return doppler_shifted.astype(cp.complex64, copy=False)
        return to_cpu_array(doppler_shifted, dtype=np.complex64)

    if USE_APPLE_GPU:
        range_win = (
            get_range_window(raw_cols, opts.simulation, opts.range_window)
            if range_window_active
            else mx.ones((1, raw_cols), dtype=mx.float32)
        )
        doppler_win = (
            get_doppler_window(raw_rows, opts.simulation, opts.doppler_window)
            if doppler_window_active
            else mx.ones((raw_rows, 1), dtype=mx.float32)
        )
        frame_gpu = mx.array(raw_frame, dtype=mx.complex64)
        freq_windowed = frame_gpu * range_win
        doppler_input = freq_windowed * doppler_win
        doppler_shifted = mx.fft.fftshift(mx.fft.fft(doppler_input, n=doppler_fft_size, axis=0), axes=(0,))
        return np.asarray(doppler_shifted, dtype=np.complex64)

    range_win = (
        get_range_window(raw_cols, opts.simulation, opts.range_window)
        if range_window_active
        else np.ones((1, raw_cols), dtype=np.float32)
    )
    doppler_win = (
        get_doppler_window(raw_rows, opts.simulation, opts.doppler_window)
        if doppler_window_active
        else np.ones((raw_rows, 1), dtype=np.float32)
    )
    freq_windowed = raw_frame * range_win
    doppler_input = freq_windowed * doppler_win
    doppler_shifted = np.fft.fftshift(np.fft.fft(doppler_input, n=doppler_fft_size, axis=0), axes=0)
    return doppler_shifted.astype(np.complex64, copy=False)


class MicroDopplerBuffer:
    def __init__(self, maxlen: int = BUFFER_LENGTH) -> None:
        self._buffer: deque[np.complex64] = deque(maxlen=max(1, int(maxlen)))

    def __len__(self) -> int:
        return len(self._buffer)

    def extend_range_bin(self, range_time, range_bin: int) -> None:
        if range_time is None:
            return
        data = to_cpu_array(range_time, dtype=np.complex64)
        if data.size == 0:
            return
        idx = min(max(0, int(range_bin)), data.shape[1] - 1)
        self._buffer.extend(data[:, idx])

    def spectrum(self):
        if len(self._buffer) < MICRO_DOPPLER_STFT_NPERSEG:
            return None
        complex_signal = np.asarray(self._buffer, dtype=np.complex64)
        f, t, zxx = stft(
            complex_signal,
            fs=1.0,
            window="hamming",
            nperseg=MICRO_DOPPLER_STFT_NPERSEG,
            noverlap=MICRO_DOPPLER_STFT_NOVERLAP,
            nfft=MICRO_DOPPLER_STFT_NFFT,
            return_onesided=False,
        )
        power_db = 20.0 * np.log10(np.abs(zxx) + 1e-12)
        power_db_shifted = np.fft.fftshift(power_db, axes=0)
        f_shifted = np.fft.fftshift(f)
        f_idx = (f_shifted > -0.5) & (f_shifted < 0.5)
        return f_shifted[f_idx], t, power_db_shifted[f_idx, :]
