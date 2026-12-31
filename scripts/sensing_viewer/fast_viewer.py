import argparse
import logging
import numpy as np
import sys
import os
import time
import threading
from queue import Queue, Empty, Full
from pathlib import Path
import struct
import datetime
import scipy.io as sio

# PyQt6 + PyQtGraph Imports
from PyQt6 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg

import zmq
from zmq.utils.monitor import recv_monitor_message

from sensing_runtime_protocol import (
    AGGREGATE_HEADER_STRUCT,
    AGGREGATE_MAGIC_VERSION,
    CALIBRATE_SYSTEM_RESPONSE_COMMAND,
    CTRL_HEADER,
    FLAG_BISTATIC,
    FLAG_ENABLE_MTI,
    FLAG_RD_WINDOWS,
    PARAMS_COMMAND,
    PORTS_COMMAND,
    PORTS_REQUEST,
    READY_COMMAND,
    ViewerPorts,
    ViewerRuntimeParams,
    build_control_command,
    build_params_request,
    decode_aggregate_sensing_payload,
    decode_sensing_payload,
    make_control_dealer,
    make_data_sub,
    make_tcp_endpoint,
    parse_params_packet,
    parse_viewer_ports,
    recv_sensing_frame,
    sensing_history_discontinuous,
)
from viewer_panel_utils import (
    CollapsibleSection,
    ViewerSettings,
    VIEWER_COLORS,
    apply_viewer_theme,
    load_viewer_setting,
    sensing_colormap,
    set_button_active,
    style_spectrum_plot,
)
from viewer_endpoint_store import load_endpoint, save_settings
from sensing_plot_axes import SensingPlotAxes
from collections import deque
from sensing_phase_calibration import estimate_phase_bias_from_samples, normalize_channel_bias_vector
from sensing_physical_axes import (
    image_bounds_from_centers,
    physical_axes,
    display_doppler_mapping,
    parse_velocity_carrier_ghz,
    format_doppler_readout,
)

from sensing_detection import (
    CleanParams,
    build_detection_views,
    estimate_clean_padding,
    run_local_psf_clean,
)
from sensing_targets import (
    OsCfarParams,
    build_direct_targets as shared_build_direct_targets,
    cluster_peak_points as shared_cluster_peak_points,
    cluster_detected_targets as shared_cluster_detected_targets,
    run_os_cfar_2d as shared_run_os_cfar_2d,
)
from sensing_viewer.parameter_wheel import ParameterWheel
from sensing_viewer.parameter_edit import is_editing, on_blur
from sensing_viewer.session import ViewerSession
from sensing_viewer.windows import WINDOWS
from sensing_viewer.processing import (
    ProcessingOptions,
    backend_stream_unsupported,
    get_rd_window_coherent_gain,
    hamming_coherent_gain,
    process_doppler_frequency_input,
    process_range_doppler_batch,
)
from sensing_viewer import backend_frames
from sensing_viewer.config import default_config, simulation_defaults
from sensing_viewer.estimation import estimate_bearing, fit_rd_peak

# ====== Backend Detection ======
from sensing_viewer.array_backend import (
    USE_NVIDIA_GPU,
    cp,
    to_cpu_array,
)


VIEWER_MODE = os.environ.get("OPENISAC_FAST_VIEWER_MODE", "mono").strip().lower()
if VIEWER_MODE not in {"mono", "bi"}:
    VIEWER_MODE = "mono"
VIEWER_CONFIG = default_config(VIEWER_MODE)
IS_BI_MODE = VIEWER_CONFIG.mode == "bi"
BACKEND_ROLE = "UE" if IS_BI_MODE else "BS"
BACKEND_SCRIPT = "plot_backend_bi_sensing.py" if IS_BI_MODE else "plot_backend_sensing.py"
RAW_SCRIPT = "plot_bi_sensing_fast.py" if IS_BI_MODE else "plot_sensing_fast.py"
SETTINGS_KEY = VIEWER_CONFIG.settings_key
DEFAULT_DATA_PORT = VIEWER_CONFIG.default_port
DEFAULT_CONTROL_PORT = VIEWER_CONFIG.default_control_port
DEFAULT_CHANNEL_COUNT = VIEWER_CONFIG.default_channels
STREAM_PREFIX = "[BI]" if IS_BI_MODE else "[AGG]"
STREAM_DESCRIPTION = "bi-sensing" if IS_BI_MODE else "aggregated sensing"
CONTROL_IDENTITY_PREFIX = "bi-sensing" if IS_BI_MODE else "sensing-fast"
LOGGER = logging.getLogger(__name__)
_DROP_WARNING_COUNTS = {}
_DROP_WARNING_LOCK = threading.Lock()


def _warn_drop(key, increment, message, *args):
    increment = max(1, int(increment))
    with _DROP_WARNING_LOCK:
        previous = _DROP_WARNING_COUNTS.get(key, 0)
        total = previous + increment
        _DROP_WARNING_COUNTS[key] = total
    if total <= 20 or previous // 100 != total // 100:
        LOGGER.warning(message + "; dropped=%d", *args, total)
    return total


# ====== Global Configuration ======
UDP_IP = "0.0.0.0"
FFT_SIZE = 1024
NUM_SYMBOLS = 100
MAX_CHUNK_SIZE = 60000
HEADER_SIZE = 12
SOCKET_BUFFER_SIZE = 8 * 1024 * 1024
MAX_RANGE_BIN = 1000
MAX_DOPPLER_BINS = 1000
RANGE_FFT_SIZE = 20480 if IS_BI_MODE else 10240
DOPPLER_FFT_SIZE = 1000
PROCESS_RANGE_FFT_SIZE = RANGE_FFT_SIZE
PROCESS_DOPPLER_FFT_SIZE = DOPPLER_FFT_SIZE
DISPLAY_RANGE_BIN_LIMIT = MAX_RANGE_BIN
DISPLAY_DOPPLER_BIN_LIMIT = MAX_DOPPLER_BINS
DEFAULT_DISPLAY_DB_MIN = -80.0
DEFAULT_DISPLAY_DB_MAX = 0.0
DISPLAY_RD_DB_MIN = DEFAULT_DISPLAY_DB_MIN
DISPLAY_RD_DB_MAX = DEFAULT_DISPLAY_DB_MAX
DISPLAY_MD_DB_MIN = DEFAULT_DISPLAY_DB_MIN
DISPLAY_MD_DB_MAX = DEFAULT_DISPLAY_DB_MAX

PENDING_VIEWER_PARAMS = ViewerRuntimeParams(
    version=0,
    flags=0,
    frame_format=0,
    wire_rows=NUM_SYMBOLS,
    wire_cols=FFT_SIZE,
    active_rows=NUM_SYMBOLS,
    active_cols=FFT_SIZE,
    frame_symbol_period=NUM_SYMBOLS,
    range_fft_size=FFT_SIZE,
    doppler_fft_size=NUM_SYMBOLS,
    compact_mask_hash=0,
)

enable_mti = True
range_window_kind = doppler_window_kind = "auto"
enable_range_window = True
enable_doppler_window = True
cfar_enabled = False
cfar_train_doppler = 20
cfar_train_range = 20
cfar_guard_doppler = 10
cfar_guard_range = 10
cfar_alpha_db = float(10.0 * np.log10(50.0))
cfar_min_range_bin = 0
cfar_dc_exclusion_bins = 0
cfar_min_power_db = 0.0
cfar_max_points = 256
cfar_os_rank_percent = 75.0
cfar_os_suppress_doppler = 2
cfar_os_suppress_range = 2
clean_loop_gain = 1.0
clean_max_targets = 64
clean_min_power_db = 10.0
CLEAN_PSF_THRESHOLD_DB = -35.0
CLEAN_MIN_HALF_WIDTH = 3
LOCAL_DETECTOR_CLEAN = "clean"
LOCAL_DETECTOR_OS_CFAR = "os_cfar"
local_detector_mode = LOCAL_DETECTOR_OS_CFAR if VIEWER_CONFIG.supports_os_cfar else LOCAL_DETECTOR_CLEAN
DELAY_ESTIMATOR_FFT = "fft"
DELAY_ESTIMATOR_MUSIC = "music"
DELAY_ESTIMATOR_CAPON = "capon"
DELAY_ESTIMATOR_ROOTMUSIC = "rootmusic"
DELAY_ESTIMATOR_ESPRIT = "esprit"
DELAY_ESTIMATOR_CHOICES = (
    DELAY_ESTIMATOR_FFT,
    DELAY_ESTIMATOR_MUSIC,
    DELAY_ESTIMATOR_CAPON,
    DELAY_ESTIMATOR_ROOTMUSIC,
    DELAY_ESTIMATOR_ESPRIT,
)
delay_estimator_mode = DELAY_ESTIMATOR_FFT
superres_peak_rel_threshold_db = -12.0
SUPERRES_DIAGONAL_LOADING = 1e-3
SUPERRES_MIN_SUBARRAY_LEN = 8
SUPERRES_MAX_SUBARRAY_LEN = 128
SUPERRES_MAX_POINTS = 256
SUPERRES_POINT_MAX_ROWS = 96
SUPERRES_POINT_MAX_ROWS_PER_K = 32
target_dbscan_min_samples = 1
PHASE_CALIBRATION_TARGET_SAMPLES = 300
PHASE_CALIBRATION_PROGRESS_INTERVAL = 25
PHASE_CALIBRATION_AUTO_SAVE = True
TARGET_SECTOR_HALF_ANGLE_DEG = 90.0
TARGET_SECTOR_POINT_LIMIT = 5
TARGET_TEXT_POINT_LIMIT = 12
TARGET_SECTOR_RANGE_RINGS = 4
TARGET_SECTOR_DEFAULT_MIN_RANGE_BIN = 0
TARGET_SECTOR_DEFAULT_MAX_RANGE_BINS = 100
DISPLAY_TIMER_INTERVAL_MS = 5

RAW_QUEUE_SIZE = 20
DISPLAY_QUEUE_SIZE = 5
DISPLAY_DOWNSAMPLE = VIEWER_CONFIG.display_downsample
BUFFER_LENGTH = 5000
MICRO_DOPPLER_STFT_NPERSEG = 256
MICRO_DOPPLER_STFT_NOVERLAP = 192
MICRO_DOPPLER_STFT_NFFT = 256
# Physical ULA element spacing in metres.  Overridden by --antenna-spacing-m and
# the UI field so this default only applies when neither source is given.
ANTENNA_SPACING_M = 42.83e-3
AGGREGATE_FRAME_QUEUE_SIZE = 20

selected_range_bin = 0
show_micro_doppler = IS_BI_MODE
display_channel = 0

processing_generation = 0


def get_processing_range_fft_size():
    return max(1, int(PROCESS_RANGE_FFT_SIZE))


def get_processing_doppler_fft_size():
    return max(1, int(PROCESS_DOPPLER_FFT_SIZE))


def get_display_range_bin_limit():
    return max(1, int(DISPLAY_RANGE_BIN_LIMIT))


def get_display_doppler_bin_limit():
    return max(1, int(DISPLAY_DOPPLER_BIN_LIMIT))


def sanitize_display_db_range(low_db, high_db):
    low = float(low_db)
    high = float(high_db)
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("Display dB range must be finite")
    if high < low:
        low, high = high, low
    if np.isclose(high, low):
        high = low + 1.0
    return float(low), float(high)


def get_delay_doppler_display_db_range():
    return sanitize_display_db_range(DISPLAY_RD_DB_MIN, DISPLAY_RD_DB_MAX)


def get_micro_doppler_display_db_range():
    return sanitize_display_db_range(DISPLAY_MD_DB_MIN, DISPLAY_MD_DB_MAX)


def get_micro_doppler_display_amplitude_norm(viewer_params, nperseg):
    raw_cols = max(1, int(viewer_params.active_cols))
    range_window_active = enable_range_window and not local_clean_disables_windows()
    md_window_gain = hamming_coherent_gain(nperseg)
    rd_range_window_gain = get_rd_window_coherent_gain(
        raw_cols, range_window_active, bool(args.sim_config), range_window_kind
    )

    # Match the MD STFT amplitude scale to the calibrated RD convention by
    # removing the range coherent gain before the slow-time STFT coherent gain.
    norm = float(raw_cols) * rd_range_window_gain * float(nperseg) * md_window_gain
    return max(float(norm), 1e-12)


def get_local_detector_label():
    if local_detector_mode == LOCAL_DETECTOR_OS_CFAR:
        return "Local OS-CFAR"
    return "Local CLEAN"


def local_clean_disables_windows():
    return delay_estimator_mode == DELAY_ESTIMATOR_FFT and local_detector_mode == LOCAL_DETECTOR_CLEAN


def get_delay_estimator_label():
    labels = {
        DELAY_ESTIMATOR_FFT: "FFT",
        DELAY_ESTIMATOR_MUSIC: "MUSIC",
        DELAY_ESTIMATOR_CAPON: "CAPON",
        DELAY_ESTIMATOR_ROOTMUSIC: "ROOTMUSIC",
        DELAY_ESTIMATOR_ESPRIT: "ESPRIT",
    }
    return labels.get(delay_estimator_mode, str(delay_estimator_mode).upper())


def delay_estimator_uses_superres():
    return delay_estimator_mode != DELAY_ESTIMATOR_FFT


def delay_estimator_outputs_spectrum():
    return delay_estimator_mode in {DELAY_ESTIMATOR_MUSIC, DELAY_ESTIMATOR_CAPON}


def next_processing_generation():
    global processing_generation
    processing_generation += 1
    return int(processing_generation)


def get_processing_generation():
    return int(processing_generation)


def get_dbscan_eps_doppler():
    return max(0, int(cfar_os_suppress_doppler)) + 1


def get_dbscan_eps_range():
    return max(0, int(cfar_os_suppress_range)) + 1


def get_local_clean_params():
    return CleanParams(
        loop_gain=float(clean_loop_gain),
        max_targets=max(1, int(clean_max_targets)),
        min_power_db=float(clean_min_power_db),
        min_range_bin=max(0, int(cfar_min_range_bin)),
        dc_exclusion_bins=max(0, int(cfar_dc_exclusion_bins)),
        psf_threshold_db=float(CLEAN_PSF_THRESHOLD_DB),
        min_half_width=max(0, int(CLEAN_MIN_HALF_WIDTH)),
    )


def get_os_cfar_params():
    return OsCfarParams(
        train_doppler=max(0, int(cfar_train_doppler)),
        train_range=max(0, int(cfar_train_range)),
        guard_doppler=max(0, int(cfar_guard_doppler)),
        guard_range=max(0, int(cfar_guard_range)),
        alpha_db=float(cfar_alpha_db),
        min_range_bin=max(0, int(cfar_min_range_bin)),
        dc_exclusion_bins=max(0, int(cfar_dc_exclusion_bins)),
        min_power_db=float(cfar_min_power_db),
        max_points=max(1, int(cfar_max_points)),
        rank_percent=float(cfar_os_rank_percent),
        suppress_doppler=max(0, int(cfar_os_suppress_doppler)),
        suppress_range=max(0, int(cfar_os_suppress_range)),
        peaks_only=bool(args.sim_config),
    )


def run_os_cfar_2d(
    rd_db,
    active_row_start=None,
    active_row_stop=None,
    active_col_start=None,
    active_col_stop=None,
    dc_center_row=None,
):
    return shared_run_os_cfar_2d(
        to_cpu_array(rd_db, dtype=np.float32),
        get_os_cfar_params(),
        active_row_start=active_row_start,
        active_row_stop=active_row_stop,
        active_col_start=active_col_start,
        active_col_stop=active_col_stop,
        dc_center_row=dc_center_row,
    )


def cluster_detected_targets(cfar_points, rd_data, point_strengths_db=None):
    return shared_cluster_detected_targets(
        cfar_points,
        rd_data,
        point_strengths_db=point_strengths_db,
        eps_doppler=get_dbscan_eps_doppler(),
        eps_range=get_dbscan_eps_range(),
        min_samples=max(1, int(target_dbscan_min_samples)),
    )


def build_direct_targets(points, rd_data, point_strengths_db=None):
    return shared_build_direct_targets(
        points,
        rd_data,
        point_strengths_db=point_strengths_db,
    )


def reset_processing_state():
    global latest_phase_bundle_frame_id, latest_phase_bundle_rd_complex
    next_processing_generation()
    for ch in CHANNELS:
        if IS_BI_MODE:
            with ch.micro_lock:
                ch.micro_doppler_buffer.clear()
        _clear_queue(ch.display_queue, f"CH{ch.ch_id + 1} display queue during processing reset")
        ch.current_display_data = {}
    _clear_queue(session.aggregate_frame_queue, "aggregate sensing queue during processing reset")
    with phase_bundle_lock:
        latest_phase_bundle_frame_id = None
        latest_phase_bundle_rd_complex = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=f"{VIEWER_CONFIG.mode} sensing viewer (fast)")
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Backend host to connect ZeroMQ sockets to (overrides saved host)",
    )
    # Keep the old data-port argument as a fallback for pre-discovery backends.
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--channels",
        type=int,
        default=DEFAULT_CHANNEL_COUNT,
        help="Logical channel count carried by the sensing stream",
    )
    parser.add_argument(
        "--main-port",
        "--control-port",
        dest="control_port",
        type=int,
        metavar="PORT",
        help=f"{BACKEND_ROLE} control port (default {DEFAULT_CONTROL_PORT}). Other ports are discovered automatically.",
    )
    parser.add_argument(
        "--display-db-min",
        type=float,
        default=DEFAULT_DISPLAY_DB_MIN,
        help="Shared default display color scale minimum in dB",
    )
    parser.add_argument(
        "--display-db-max",
        type=float,
        default=DEFAULT_DISPLAY_DB_MAX,
        help="Shared default display color scale maximum in dB",
    )
    parser.add_argument(
        "--delay-doppler-db-min",
        type=float,
        default=None,
        help="Delay-Doppler display color scale minimum in dB",
    )
    parser.add_argument(
        "--delay-doppler-db-max",
        type=float,
        default=None,
        help="Delay-Doppler display color scale maximum in dB",
    )
    parser.add_argument(
        "--micro-doppler-db-min",
        type=float,
        default=None,
        help="Micro-Doppler display color scale minimum in dB",
    )
    parser.add_argument(
        "--micro-doppler-db-max",
        type=float,
        default=None,
        help="Micro-Doppler display color scale maximum in dB",
    )
    parser.add_argument(
        "--antenna-spacing-m",
        type=float,
        default=None,
        help=(
            "Physical ULA antenna element spacing in metres (default: 42.83e-3 m = "
            "lambda/2 @ 3.5 GHz). Used for angle-of-arrival estimation."
        ),
    )
    parser.add_argument(
        "--sim-config",
        type=Path,
        help="Connect to this local BS/UE simulation YAML with independent viewer settings",
    )
    parser.add_argument("--title")
    parser.add_argument("--display-range-bins", type=int)
    parser.add_argument("--display-doppler-bins", type=int)
    parser.add_argument(
        "--backend", action="store_true", help=f"Display {BACKEND_ROLE}-computed RD and metadata"
    )
    options = parser.parse_args(argv)
    if options.control_port is not None and not 1 <= options.control_port <= 65535:
        parser.error("--main-port must be between 1 and 65535")
    return options


class ChannelRuntime:
    def __init__(self, ch_id, udp_port, control_port):
        self.ch_id = ch_id
        self.udp_port = udp_port
        self.control_port = control_port

        self.display_queue = Queue(maxsize=DISPLAY_QUEUE_SIZE)

        self.sender_ip = None
        self.sender_lock = threading.Lock()

        if IS_BI_MODE:
            self.micro_doppler_buffer = deque(maxlen=BUFFER_LENGTH)
            self.micro_lock = threading.Lock()

        self.current_display_data = {}
        self.last_frame_id = None
        self.viewer_params = PENDING_VIEWER_PARAMS
        self.viewer_params_lock = threading.Lock()
        self.last_param_summary = self.viewer_params.describe()
        self.last_param_error = None


args = argparse.Namespace(sim_config=None)
CHANNELS = []
phase_bundle_lock = threading.Lock()
latest_phase_bundle_frame_id = None
latest_phase_bundle_rd_complex = None
session: ViewerSession | None = None


def configure_session(argv=None, *, persist=True) -> ViewerSession:
    """Resolve CLI and preferences on explicit launch, before opening sockets."""
    global args, sim_settings, SETTINGS_KEY, DISPLAY_DOWNSAMPLE, DISPLAY_TIMER_INTERVAL_MS
    global HOST, UDP_PORT, ANTENNA_SPACING_M, CHANNELS, session
    global DISPLAY_RD_DB_MIN, DISPLAY_RD_DB_MAX, DISPLAY_MD_DB_MIN, DISPLAY_MD_DB_MAX
    global latest_phase_bundle_frame_id, latest_phase_bundle_rd_complex, display_channel
    if session is not None and session.running:
        raise RuntimeError("Close the active viewer session before reconfiguring")
    SETTINGS_KEY = VIEWER_CONFIG.settings_key
    DISPLAY_DOWNSAMPLE = VIEWER_CONFIG.display_downsample
    DISPLAY_TIMER_INTERVAL_MS = 5
    ANTENNA_SPACING_M = 42.83e-3
    latest_phase_bundle_frame_id = latest_phase_bundle_rd_complex = None
    display_channel = 0
    args = parse_args(argv)
    if args.backend:
        SETTINGS_KEY = BACKEND_SCRIPT.removesuffix(".py")
        DISPLAY_TIMER_INTERVAL_MS = 20
    sim_settings = {}
    args.legacy_capture = 19640
    if args.sim_config:
        import yaml

        config = yaml.safe_load(args.sim_config.read_text())
        sim_settings = simulation_defaults(config, IS_BI_MODE)
        SETTINGS_KEY += "_sim"
        DISPLAY_DOWNSAMPLE = 1
        DISPLAY_TIMER_INTERVAL_MS = 100
        if not IS_BI_MODE:
            args.legacy_capture = config["sensing"].get("capture_port", 19640)
        network = config["network_output"]
        args.host = "127.0.0.1"
        args.port = network["bi_sensing_port" if IS_BI_MODE else "mono_sensing_port"]
        args.control_port = network["control_port"]
        args.channels = 1 if IS_BI_MODE else config["sensing"]["rx_channel_count"]
        args.antenna_spacing_m = config["simulation"].get("array_spacing_m")
    _saved_host, _saved_port = load_endpoint(SETTINGS_KEY, "127.0.0.1", DEFAULT_DATA_PORT)
    _saved_control_port = load_viewer_setting(SETTINGS_KEY, "control_port", DEFAULT_CONTROL_PORT)
    args.port = int(args.port if args.port is not None else _saved_port)
    if args.control_port is None:
        try:
            args.control_port = int(_saved_control_port)
        except (TypeError, ValueError):
            args.control_port = DEFAULT_CONTROL_PORT
    if not 1 <= args.control_port <= 65535:
        args.control_port = DEFAULT_CONTROL_PORT
    UDP_PORT = int(args.port)
    if args.antenna_spacing_m is not None and args.antenna_spacing_m > 0.0:
        ANTENNA_SPACING_M = float(args.antenna_spacing_m)
    shared_display_db_min, shared_display_db_max = sanitize_display_db_range(
        args.display_db_min,
        args.display_db_max,
    )
    DISPLAY_RD_DB_MIN, DISPLAY_RD_DB_MAX = sanitize_display_db_range(
        args.delay_doppler_db_min if args.delay_doppler_db_min is not None else shared_display_db_min,
        args.delay_doppler_db_max if args.delay_doppler_db_max is not None else shared_display_db_max,
    )
    DISPLAY_MD_DB_MIN, DISPLAY_MD_DB_MAX = sanitize_display_db_range(
        args.micro_doppler_db_min if args.micro_doppler_db_min is not None else shared_display_db_min,
        args.micro_doppler_db_max if args.micro_doppler_db_max is not None else shared_display_db_max,
    )
    HOST = str(getattr(args, "host", None) or _saved_host or "127.0.0.1").strip() or "127.0.0.1"
    if persist:
        save_settings(SETTINGS_KEY, {"host": HOST, "control_port": args.control_port})
    initial_channel_count = 1 if IS_BI_MODE else max(1, int(args.channels))
    CHANNELS = [ChannelRuntime(idx, UDP_PORT, args.control_port) for idx in range(initial_channel_count)]
    if not CHANNELS:
        CHANNELS = [ChannelRuntime(0, DEFAULT_DATA_PORT, args.control_port)]
    # The backend host is a fixed connect target under ZeroMQ, so every channel's
    # control sender is known up front instead of being discovered from packets.
    for _ch in CHANNELS:
        _ch.sender_ip = HOST
    session = ViewerSession(
        make_tcp_endpoint(HOST, args.control_port), CONTROL_IDENTITY_PREFIX, AGGREGATE_FRAME_QUEUE_SIZE
    )
    return session


def get_viewer_params(ch):
    with ch.viewer_params_lock:
        return ch.viewer_params


def set_viewer_params(ch, viewer_params):
    with ch.viewer_params_lock:
        ch.viewer_params = viewer_params
        ch.last_param_summary = viewer_params.describe()
        ch.last_param_error = None


def stream_mismatch(params):
    """Explain how to open the advertised stream without changing radio settings."""
    if args.backend:
        if not params.is_dense_range_doppler():
            return f"Raw stream · use {RAW_SCRIPT} or set sensing.backend_processing_enabled: true on {BACKEND_ROLE}"
        if bool(params.flags & FLAG_BISTATIC) != IS_BI_MODE:
            return f"Expected {BACKEND_ROLE} data · check Backend IP and Main port"
    elif backend_stream_unsupported(params):
        return f"Backend RD stream · use {BACKEND_SCRIPT}"
    return None


def warn_unsupported_backend_payload(prefix, kind, frame_id=None):
    frame_text = "" if frame_id is None else f" frame {int(frame_id)}"
    _warn_drop(
        f"unsupported_backend_payload:{kind}",
        1,
        "%s unexpected backend %s%s · use %s",
        prefix,
        kind,
        frame_text,
        BACKEND_SCRIPT,
    )


def _clear_queue(queue_obj, queue_name="viewer queue"):
    dropped = 0
    while True:
        try:
            queue_obj.get_nowait()
            dropped += 1
        except Empty:
            break
        except Exception:
            break
    if dropped > 0:
        LOGGER.warning("Cleared %s; dropping %d queued items", queue_name, dropped)
    return dropped


def _clear_control_tx_queue():
    _clear_queue(session.control_tx_queue, "control TX queue")


def queue_startup_backend_sync():
    with session.startup_sync_lock:
        generation = (session.connection_generation, session.backend_session_generation)
        if session.startup_sync_queued_generation == generation:
            return
        try:
            session.startup_sync_queue.put_nowait(generation)
            session.startup_sync_queued_generation = generation
        except Full:
            LOGGER.warning("Startup sync queue full; dropping sync request for generation %s", generation)


def _reset_backend_viewer_state():
    session.ports = None
    for ch in CHANNELS:
        set_viewer_params(ch, PENDING_VIEWER_PARAMS)
        ch.last_frame_id = None
        ch.current_display_data = {}
        ch.last_param_error = None
        _clear_queue(ch.display_queue)
        if IS_BI_MODE:
            with ch.micro_lock:
                ch.micro_doppler_buffer.clear()
    _clear_queue(session.aggregate_frame_queue)
    _clear_queue(session.radio_params_queue)


def _invalidate_backend_session():
    with session.startup_sync_lock:
        session.backend_session_generation += 1
        session.startup_sync_queued_generation = None
        _clear_queue(session.startup_sync_queue, "startup sync queue")
    _clear_control_tx_queue()
    _reset_backend_viewer_state()
    LOGGER.info("Backend control connection lost; waiting for fresh parameters and controls")


def reconnect_backend(host, main_port):
    global HOST
    host = (host or "").strip() or "127.0.0.1"
    new_endpoint = make_tcp_endpoint(host, main_port)
    new_socket = make_control_dealer(
        new_endpoint,
        identity=f"{CONTROL_IDENTITY_PREFIX}-{os.getpid()}-{int(time.time() * 1000)}",
    )
    with session.control_socket_lock:
        old_socket = session.control_socket
        _reset_backend_viewer_state()
        args.control_port = main_port
        HOST = host
        session.endpoint = new_endpoint
        session.control_socket = new_socket
        session.connection_generation += 1
        _clear_control_tx_queue()
        for ch in CHANNELS:
            with ch.sender_lock:
                ch.sender_ip = HOST
                ch.control_port = main_port
        old_socket.close(0)
    print(f"[CTRL] Reconnected viewer sockets to backend {HOST}")
    request_viewer_params(0 if CHANNELS else None)


def _ensure_channel_count(expected_count, reason="auto-detect"):
    global CHANNELS, display_channel, latest_phase_bundle_frame_id, latest_phase_bundle_rd_complex
    expected_count = max(1, int(expected_count))
    current_count = len(CHANNELS)
    if expected_count == current_count:
        return False

    base_control_port = CHANNELS[0].control_port if CHANNELS else args.control_port
    base_sender_ip = CHANNELS[0].sender_ip if CHANNELS else None
    base_params = get_viewer_params(CHANNELS[0]) if CHANNELS else PENDING_VIEWER_PARAMS

    new_channels = []
    for ch_idx in range(expected_count):
        if ch_idx < current_count:
            ch = CHANNELS[ch_idx]
        else:
            ch = ChannelRuntime(ch_idx, UDP_PORT, base_control_port)
            with ch.sender_lock:
                ch.sender_ip = base_sender_ip
            set_viewer_params(ch, base_params)
        new_channels.append(ch)

    for ch_idx, ch in enumerate(new_channels):
        ch.ch_id = ch_idx
        _clear_queue(ch.display_queue)
        ch.current_display_data = {}
        ch.last_frame_id = None
        if IS_BI_MODE:
            with ch.micro_lock:
                ch.micro_doppler_buffer.clear()

    CHANNELS = new_channels
    display_channel = max(0, min(display_channel, len(CHANNELS) - 1))
    _clear_queue(session.aggregate_frame_queue)
    with phase_bundle_lock:
        latest_phase_bundle_frame_id = None
        latest_phase_bundle_rd_complex = None
    print(f"[AGG] Auto-adjusted logical channel count: {current_count} -> {expected_count} ({reason})")
    return True


# ====== Network + Control ======
def _get_target_channels(target_ch_id=None):
    if target_ch_id is None:
        return CHANNELS
    if target_ch_id < 0 or target_ch_id >= len(CHANNELS):
        return []
    return [CHANNELS[target_ch_id]]


def _get_control_endpoint(target_ch_id=None):
    targets = _get_target_channels(target_ch_id)
    if not targets:
        return None
    for ch in targets:
        with ch.sender_lock:
            if ch.sender_ip is not None:
                return ch.sender_ip, ch.control_port
    return None


def _current_control_channel_id():
    if not CHANNELS:
        return None
    return max(0, min(display_channel, len(CHANNELS) - 1))


def _send_control_packet(packet, endpoint, error_prefix):
    if endpoint is None:
        LOGGER.warning("%s; no endpoint is available, dropping control packet", error_prefix)
        return False
    try:
        session.control_tx_queue.put_nowait((packet, endpoint, error_prefix))
        return True
    except Full:
        try:
            session.control_tx_queue.get_nowait()
            LOGGER.warning("Control TX queue full; dropping oldest queued control packet")
        except Empty:
            pass
        try:
            session.control_tx_queue.put_nowait((packet, endpoint, error_prefix))
            return True
        except Exception as e:
            LOGGER.warning("%s; dropping control packet: %s", error_prefix, e)
            print(f"{error_prefix}: control TX queue full: {e}")
            return False
    except Exception as e:
        LOGGER.warning("%s; dropping control packet: %s", error_prefix, e)
        print(f"{error_prefix}: {e}")
        return False


def _flush_control_tx_queue(local_socket):
    while True:
        try:
            packet, _endpoint, error_prefix = session.control_tx_queue.get_nowait()
        except Empty:
            break
        except Exception:
            break
        try:
            local_socket.send(packet, flags=zmq.NOBLOCK)
        except zmq.Again:
            try:
                session.control_tx_queue.put_nowait((packet, _endpoint, error_prefix))
            except Exception:
                LOGGER.warning(
                    "%s via %s: send would block and retry queue is full; dropping control packet",
                    error_prefix,
                    session.endpoint,
                )
                print(f"{error_prefix} via {session.endpoint}: send would block")
            break
        except Exception as e:
            LOGGER.warning(
                "%s via %s failed; dropping control packet: %s",
                error_prefix,
                session.endpoint,
                e,
            )
            print(f"{error_prefix} via {session.endpoint}: {e}")


def send_control_command(cmd_id, value, target_ch_id=None):
    endpoint = _get_control_endpoint(target_ch_id)
    if endpoint is None:
        print("Error: Invalid target channel")
        return

    command_data = build_control_command(cmd_id, int(value))
    if _send_control_packet(command_data, endpoint, "Failed to send command"):
        ip, cport = endpoint
        target_desc = "all channels" if target_ch_id is None else f"CH{target_ch_id + 1}"
        print(f"Sent {cmd_id.decode(errors='ignore').strip()}={value} to {target_desc} via {ip}:{cport}")


def send_shared_control_command(cmd_id, value):
    endpoint = _get_control_endpoint(None)
    if endpoint is None:
        print("Error: Shared sensing sender not detected yet.")
        return

    command_data = build_control_command(cmd_id, int(value))
    if _send_control_packet(command_data, endpoint, "Failed to send shared command"):
        ip, cport = endpoint
        print(f"Sent shared {cmd_id.decode(errors='ignore').strip()}={value} via {ip}:{cport}")


def request_shared_viewer_params():
    endpoint = _get_control_endpoint(None)
    if endpoint is None:
        return

    request_packet = build_params_request(PORTS_REQUEST)
    _send_control_packet(request_packet, endpoint, "Failed to request shared viewer params")


def request_viewer_params(target_ch_id=None):
    endpoint = _get_control_endpoint(target_ch_id)
    if endpoint is None:
        return

    request_packet = build_params_request(PORTS_REQUEST)
    _send_control_packet(request_packet, endpoint, "Failed to request viewer params")


def send_skip_command():
    ch_id = _current_control_channel_id()
    if ch_id is None:
        return

    ch = CHANNELS[ch_id]
    with ch.sender_lock:
        has_sender = ch.sender_ip is not None
    if not has_sender:
        print("Error: Shared sensing sender not detected yet.")
        return

    request_shared_viewer_params()
    send_shared_control_command(b"SKIP", 1)
    request_shared_viewer_params()


def send_startup_backend_sync(strd_value, mti_enabled):
    """Apply the bistatic viewer's initial UE processing settings."""
    send_skip_command()
    time.sleep(0.02)
    send_mti_command(mti_enabled)
    time.sleep(0.02)
    send_strd_command(strd_value)


def _queue_display_frame(ch, frame_item):
    if ch.display_queue.full():
        try:
            ch.display_queue.get_nowait()
            _warn_drop(
                f"display_queue_oldest:{ch.ch_id}",
                1,
                "CH%d display queue full; dropping oldest display frame",
                ch.ch_id + 1,
            )
        except Empty:
            pass
    try:
        ch.display_queue.put_nowait(frame_item)
    except Full:
        _warn_drop(
            f"display_queue_newest:{ch.ch_id}",
            1,
            "CH%d display queue remained full; dropping newest display frame",
            ch.ch_id + 1,
        )


def _queue_aggregate_frame(frame_id, channel_frames):
    if session.aggregate_frame_queue.full():
        try:
            session.aggregate_frame_queue.get_nowait()
            _warn_drop(
                "aggregate_queue_oldest",
                1,
                "Aggregate sensing queue full; dropping oldest frame before queuing frame %d",
                frame_id,
            )
        except Empty:
            pass
    try:
        session.aggregate_frame_queue.put_nowait((int(frame_id), channel_frames))
    except Full:
        _warn_drop(
            "aggregate_queue_newest",
            1,
            "Aggregate sensing queue remained full; dropping newest frame %d",
            frame_id,
        )


def _handle_viewer_params(target_channels, params, prefix):
    if params.aggregated_stream() and not IS_BI_MODE:
        _ensure_channel_count(params.stream_channel_count, reason="viewer params")
        target_channels = CHANNELS
    for ch in target_channels:
        set_viewer_params(ch, params)
    print(f"{prefix} Viewer params: {params.describe()}")
    mismatch = stream_mismatch(params)
    if mismatch:
        LOGGER.warning("%s %s", prefix, mismatch)
    # Push any radio params the backend provided so the Qt timer can apply them
    # on the main thread (center_freq, sample_rate, antenna_spacing).
    radio = {"frame_decimation": params.frame_decimation, "stream_mismatch": mismatch}
    radio["rd_mti_cutoff"] = params.rd_mti_cutoff()
    radio["rd_mti_custom"] = params.rd_mti_custom()
    if args.backend:
        radio["backend_params"] = params
    elif not IS_BI_MODE:
        radio["frontend_params"] = params
    if params.center_freq_hz > 0.0:
        radio["center_freq_hz"] = params.center_freq_hz
    if params.sample_rate_hz > 0.0:
        radio["sample_rate_hz"] = params.sample_rate_hz
    if params.antenna_spacing_m > 0.0:
        radio["antenna_spacing_m"] = params.antenna_spacing_m
    if radio:
        try:
            session.radio_params_queue.put_nowait(radio)
        except Full:
            LOGGER.warning("Radio-parameter queue full; dropping newest parameter update")


def _aggregate_logical_channel_count(payload):
    if len(payload) < AGGREGATE_HEADER_STRUCT.size:
        return None
    try:
        magic_version, channel_count, _, channel_mask, _ = AGGREGATE_HEADER_STRUCT.unpack_from(payload)
    except struct.error:
        return None
    if magic_version != AGGREGATE_MAGIC_VERSION:
        return None
    highest_channel = max(
        [bit for bit in range(32) if channel_mask & (1 << bit)],
        default=(int(channel_count) - 1),
    )
    return max(int(channel_count), highest_channel + 1)


def _dispatch_aggregate_payload(frame_id_hint, aggregate_payload, viewer_params, prefix):
    detected_count = _aggregate_logical_channel_count(aggregate_payload)
    if detected_count is not None:
        _ensure_channel_count(detected_count, reason="aggregate frame")

    _, decoded_frames = decode_aggregate_sensing_payload(frame_id_hint, aggregate_payload, viewer_params)
    bundle_frame_id = int(frame_id_hint)
    channel_frames = [None] * len(CHANNELS)
    for ch_id, decoded in decoded_frames:
        if ch_id < 0 or ch_id >= len(CHANNELS):
            LOGGER.warning(
                "%s dropping channel %d from aggregate frame %d: viewer has %d channels",
                prefix,
                ch_id,
                decoded.frame_id,
                len(CHANNELS),
            )
            print(
                f"{prefix} Dropping channel {ch_id} from aggregate frame {decoded.frame_id}: "
                f"viewer only has {len(CHANNELS)} channels"
            )
            continue
        bundle_frame_id = int(decoded.frame_id)
        channel_frames[ch_id] = decoded.matrix
    if any(frame is not None for frame in channel_frames):
        _queue_aggregate_frame(bundle_frame_id, channel_frames)


def control_receiver():
    print(f"[CTRL] DEALER connected to {session.endpoint} for viewer params/control replies")
    poller = None
    local_socket = None
    monitor_socket = None
    local_generation = -1
    reconnect_pending = False
    advertised = None
    while session.running:
        try:
            # The DEALER socket is not thread-safe, so this thread owns actual
            # send/recv. UI callbacks enqueue packets instead of touching it.
            with session.control_socket_lock:
                if local_generation != session.connection_generation:
                    if monitor_socket is not None:
                        monitor_socket.close(0)
                    local_socket = session.control_socket
                    local_generation = session.connection_generation
                    advertised = None
                    monitor_socket = local_socket.get_monitor_socket(
                        events=zmq.EVENT_CONNECTED | zmq.EVENT_DISCONNECTED,
                    )
                    reconnect_pending = False
                    poller = zmq.Poller()
                    poller.register(local_socket, zmq.POLLIN)
                    poller.register(monitor_socket, zmq.POLLIN)
                    print(f"[CTRL] DEALER connected to {session.endpoint} for viewer params/control replies")
                _flush_control_tx_queue(local_socket)
                events = dict(poller.poll(timeout=20))
                if monitor_socket in events:
                    while monitor_socket.poll(0):
                        event = recv_monitor_message(monitor_socket, flags=zmq.NOBLOCK)["event"]
                        if event == zmq.EVENT_DISCONNECTED:
                            reconnect_pending = True
                            advertised = None
                            _invalidate_backend_session()
                        elif event == zmq.EVENT_CONNECTED and reconnect_pending:
                            reconnect_pending = False
                            request_viewer_params(0 if CHANNELS else None)
                if local_socket not in events:
                    continue
                parts = local_socket.recv_multipart(flags=zmq.NOBLOCK)
                if reconnect_pending:
                    continue
        except zmq.Again:
            continue
        except Exception as e:
            if session.running:
                LOGGER.warning("Fast viewer control receive failed: %s", e)
                print(f"[CTRL] Socket error: {e}")
            continue

        data = parts[-1] if parts else b""
        try:
            if len(data) < 8 or data[:4] != CTRL_HEADER:
                _warn_drop(
                    "invalid_control_packet",
                    1,
                    "Fast viewer dropped an invalid control packet with %d bytes",
                    len(data),
                )
                continue

            if local_generation != session.connection_generation:
                continue
            command = data[4:8]
            if command == PORTS_COMMAND:
                advertised = parse_viewer_ports(data)
            elif command == PARAMS_COMMAND:
                params = parse_params_packet(data)
                if params is not None:
                    # Older backends ignore the opt-in request value and send only PARM.
                    ports = advertised or ViewerPorts(
                        UDP_PORT,
                        0 if IS_BI_MODE or params.is_compact_mask() else args.legacy_capture,
                        bistatic=IS_BI_MODE,
                    )
                    with session.control_socket_lock:
                        if local_generation != session.connection_generation:
                            continue
                        _handle_viewer_params(CHANNELS, params, "[CTRL]")
                        for ch in CHANNELS:
                            ch.udp_port = ports.data
                        session.ports = ports
                    if IS_BI_MODE and not args.backend and not backend_stream_unsupported(params):
                        queue_startup_backend_sync()
                else:
                    _warn_drop(
                        "invalid_params_packet",
                        1,
                        "Fast viewer dropped an invalid params packet with %d bytes",
                        len(data),
                    )
            elif command == READY_COMMAND:
                if CHANNELS and (
                    get_viewer_params(CHANNELS[0]).version == 0 or CHANNELS[0].last_param_error is not None
                ):
                    request_viewer_params(0)
        except Exception as e:
            LOGGER.warning("Fast viewer dropped an invalid control reply: %s", e)
            print(f"[CTRL] Receiver error: {e}")

    try:
        if monitor_socket is not None:
            monitor_socket.close(0)
    except Exception:
        pass


def data_receiver():
    import time as _time

    sock = None
    poller = None
    local_generation = -1
    frame_counter = 0

    logged_waiting_for_params = False
    _last_param_retry_t = 0.0
    _PARAM_RETRY_INTERVAL = 0.5

    def _request_params_if_needed(reason):
        nonlocal logged_waiting_for_params, _last_param_retry_t
        if not CHANNELS or get_viewer_params(CHANNELS[0]).version != 0:
            return False

        now = _time.monotonic()
        if now - _last_param_retry_t < _PARAM_RETRY_INTERVAL:
            return False

        if not logged_waiting_for_params:
            print(reason)
            logged_waiting_for_params = True
        request_viewer_params(0)
        _last_param_retry_t = now
        return True

    def stream_key():
        return session.connection_generation, session.backend_session_generation, HOST, session.ports

    while session.running:
        generation = stream_key()
        _, _, host, ports = generation
        if local_generation != generation:
            if sock is not None:
                sock.close(0)
                sock = None
            if ports is None:
                _request_params_if_needed(f"{STREAM_PREFIX} Discovering viewer ports...")
                _time.sleep(0.05)
                continue
            endpoint = make_tcp_endpoint(host, ports.data)
            try:
                sock = make_data_sub(endpoint, rcvhwm=4)
            except Exception as e:
                print(f"{STREAM_PREFIX} Sensing SUB connect error: {e}")
                _time.sleep(0.5)
                continue
            poller = zmq.Poller()
            poller.register(sock, zmq.POLLIN)
            local_generation = generation
            logged_waiting_for_params = False
            print(f"{STREAM_PREFIX} Subscribed to {STREAM_DESCRIPTION} stream at {endpoint}")

        try:
            events = dict(poller.poll(timeout=150))
        except Exception as e:
            if session.running:
                LOGGER.warning("%s sensing poll failed: %s", STREAM_PREFIX, e)
                print(f"{STREAM_PREFIX} Socket error: {e}")
            continue

        if local_generation != stream_key():
            continue
        if sock not in events:
            # Periodic params retry so a viewer started mid-run converges
            # without waiting for the next READY heartbeat.
            _request_params_if_needed(
                f"{STREAM_PREFIX} Viewer params not yet received; requesting from backend..."
            )
            continue

        try:
            frame = recv_sensing_frame(sock, flags=zmq.NOBLOCK)
            if frame is None:
                continue
            data_payload, metadata_payload = frame
            _request_params_if_needed(
                f"{STREAM_PREFIX} Viewer params not yet received; requesting from backend..."
            )

            viewer_params = get_viewer_params(CHANNELS[0]) if CHANNELS else PENDING_VIEWER_PARAMS

            if viewer_params.version and stream_mismatch(viewer_params):
                continue
            if args.backend and viewer_params.version:
                frame_counter += 1
                _queue_aggregate_frame(
                    *backend_frames.decode_bundle(
                        data_payload, metadata_payload, viewer_params, frame_id_hint=frame_counter
                    )
                )
                continue

            if IS_BI_MODE:
                if viewer_params.version == 0:
                    _request_params_if_needed(
                        f"{STREAM_PREFIX} Single-channel stream detected before viewer params arrived; requesting params"
                    )
                    _warn_drop(
                        "missing_params_bi",
                        1,
                        "%s dropping single-channel sensing frame because viewer parameters are unavailable",
                        STREAM_PREFIX,
                    )
                    continue
                if metadata_payload is not None:
                    warn_unsupported_backend_payload(STREAM_PREFIX, "sensing frame")
                    continue
                if not data_payload:
                    continue
                frame_counter += 1
                decoded = decode_sensing_payload(frame_counter, data_payload, viewer_params)
                _queue_aggregate_frame(decoded.frame_id, [decoded.matrix])
                continue

            if not viewer_params.aggregated_stream() and viewer_params.version == 0:
                if data_payload:
                    detected_count = _aggregate_logical_channel_count(data_payload)
                    if detected_count is not None:
                        _ensure_channel_count(detected_count, reason="aggregate frame")
                _request_params_if_needed(
                    f"{STREAM_PREFIX} Aggregate stream detected before viewer params arrived; requesting params"
                )
                _warn_drop(
                    "missing_params_aggregate",
                    1,
                    "%s dropping aggregate sensing frame because viewer parameters are unavailable",
                    STREAM_PREFIX,
                )
                continue

            if metadata_payload is not None:
                warn_unsupported_backend_payload(STREAM_PREFIX, "aggregate sensing frame")
                continue
            if not data_payload:
                continue
            if len(data_payload) < 4 or struct.unpack("!I", data_payload[:4])[0] != AGGREGATE_MAGIC_VERSION:
                LOGGER.warning(
                    "%s dropping non-aggregated sensing frame; legacy per-channel mode is unsupported",
                    STREAM_PREFIX,
                )
                print(
                    f"{STREAM_PREFIX} Ignoring non-aggregated sensing frame; legacy per-channel mode is no longer supported"
                )
                continue
            _dispatch_aggregate_payload(int(0), data_payload, viewer_params, STREAM_PREFIX)

        except Exception as e:
            LOGGER.warning("%s dropped a received sensing frame: %s", STREAM_PREFIX, e)
            print(f"{STREAM_PREFIX} Receiver error: {e}")
            for ch in CHANNELS:
                ch.last_param_error = str(e)
            request_viewer_params(0 if CHANNELS else None)

    if sock is not None:
        sock.close(0)


def processing_options() -> ProcessingOptions:
    """Snapshot display and detector settings for the next transform."""
    windows = not local_clean_disables_windows()
    return ProcessingOptions(
        range_fft_size=get_processing_range_fft_size(),
        doppler_fft_size=get_processing_doppler_fft_size(),
        display_range_bins=get_display_range_bin_limit(),
        micro_bin=selected_range_bin if IS_BI_MODE else None,
        return_range_time=IS_BI_MODE,
        display_doppler_bins=get_display_doppler_bin_limit(),
        enable_range_window=enable_range_window and windows,
        enable_doppler_window=enable_doppler_window and windows,
        simulation=bool(args.sim_config),
        range_window=range_window_kind,
        doppler_window=doppler_window_kind,
    )


def _display_doppler_row_bounds(total_rows, display_doppler_bins, downsample=1):
    total_rows = max(0, int(total_rows))
    if total_rows <= 0:
        return 0, 0, max(1, int(downsample))
    ds = max(1, int(downsample))
    visible_rows = max(1, int(display_doppler_bins))
    center_idx = total_rows // 2
    row_start = max(0, center_idx - visible_rows // 2)
    row_stop = min(total_rows, row_start + visible_rows)
    return row_start, row_stop, ds


def _build_local_max_mask_2d(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.size == 0:
        return np.zeros_like(values, dtype=bool)

    rows, cols = values.shape
    maxima = np.isfinite(values)
    strict = np.zeros((rows, cols), dtype=bool)
    neg_inf = float("-inf")
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            shifted = np.full((rows, cols), neg_inf, dtype=np.float64)
            src_r0 = max(0, -dr)
            src_r1 = min(rows, rows - dr) if dr >= 0 else rows
            src_c0 = max(0, -dc)
            src_c1 = min(cols, cols - dc) if dc >= 0 else cols
            dst_r0 = max(0, dr)
            dst_r1 = dst_r0 + (src_r1 - src_r0)
            dst_c0 = max(0, dc)
            dst_c1 = dst_c0 + (src_c1 - src_c0)
            if src_r1 > src_r0 and src_c1 > src_c0:
                shifted[dst_r0:dst_r1, dst_c0:dst_c1] = values[src_r0:src_r1, src_c0:src_c1]
            maxima &= values >= shifted
            strict |= values > shifted
    return maxima & strict


def _is_cupy_array(arr):
    if cp is None:
        return False
    return isinstance(arr, cp.ndarray)


def _select_superres_subarray_length(vector_len):
    vector_len = max(0, int(vector_len))
    if vector_len < SUPERRES_MIN_SUBARRAY_LEN:
        return 0
    upper = min(SUPERRES_MAX_SUBARRAY_LEN, vector_len - 1)
    if upper < SUPERRES_MIN_SUBARRAY_LEN:
        return 0
    return int(np.clip(vector_len // 2, SUPERRES_MIN_SUBARRAY_LEN, upper))


def _build_spatially_smoothed_covariance(row_vector):
    row_vector = np.asarray(row_vector, dtype=np.complex128).reshape(-1)
    vector_len = int(row_vector.size)
    subarray_len = _select_superres_subarray_length(vector_len)
    if subarray_len <= 0:
        return None

    subarrays = np.lib.stride_tricks.sliding_window_view(row_vector, subarray_len)
    snapshot_count = int(subarrays.shape[0])
    if snapshot_count < 2:
        return None

    covariance_f = (subarrays.T @ np.conjugate(subarrays)) / float(snapshot_count)
    if not np.all(np.isfinite(covariance_f)):
        return None

    reversal = np.eye(subarray_len, dtype=np.complex128)[:, ::-1]
    covariance_fb = 0.5 * (covariance_f + reversal @ np.conjugate(covariance_f) @ reversal)
    trace_scale = float(np.real(np.trace(covariance_fb))) / max(1, subarray_len)
    if not np.isfinite(trace_scale) or trace_scale <= 0.0:
        trace_scale = 1.0
    covariance = covariance_fb + (
        SUPERRES_DIAGONAL_LOADING * trace_scale * np.eye(subarray_len, dtype=np.complex128)
    )
    if not np.all(np.isfinite(covariance)):
        return None

    return covariance, subarray_len, snapshot_count


def _estimate_mdl_source_count(eigenvalues, snapshot_count):
    eigenvalues = np.asarray(np.real(eigenvalues), dtype=np.float64).reshape(-1)
    order = np.argsort(eigenvalues)[::-1]
    sorted_values = np.maximum(eigenvalues[order], 1e-12)
    dim = int(sorted_values.size)
    if dim <= 1:
        return 0, sorted_values, np.full((dim,), np.inf, dtype=np.float64)

    snapshot_count = max(1, int(snapshot_count))
    mdl_scores = np.full((dim,), np.inf, dtype=np.float64)
    log_snapshot_count = np.log(float(snapshot_count))
    for source_count in range(dim):
        noise_count = dim - source_count
        if noise_count <= 0:
            continue
        noise_eigs = sorted_values[source_count:]
        arithmetic_mean = float(np.mean(noise_eigs))
        geometric_mean = float(np.exp(np.mean(np.log(np.maximum(noise_eigs, 1e-12)))))
        if arithmetic_mean <= 0.0 or geometric_mean <= 0.0:
            continue
        ratio = geometric_mean / arithmetic_mean
        if not np.isfinite(ratio) or ratio <= 0.0:
            continue
        mdl_scores[source_count] = (
            -snapshot_count * noise_count * np.log(ratio)
            + 0.5 * source_count * (2 * dim - source_count) * log_snapshot_count
        )
    best_source_count = int(np.argmin(mdl_scores))
    return max(0, min(best_source_count, dim - 1)), sorted_values, mdl_scores


def _estimate_mdl_source_count_batch_gpu(eigenvalues_desc, snapshot_count):
    eigenvalues_desc = cp.asarray(cp.real(eigenvalues_desc), dtype=cp.float64)
    row_count, dim = eigenvalues_desc.shape
    if dim <= 1:
        return cp.zeros((row_count,), dtype=cp.int32), eigenvalues_desc, cp.full((row_count, dim), cp.inf)

    snapshot_count = max(1, int(snapshot_count))
    safe_eigs = cp.maximum(eigenvalues_desc, 1e-12)
    mdl_scores = cp.full((row_count, dim), cp.inf, dtype=cp.float64)
    log_snapshot_count = float(np.log(float(snapshot_count)))
    for source_count in range(dim):
        noise_count = dim - source_count
        if noise_count <= 0:
            continue
        noise_eigs = safe_eigs[:, source_count:]
        arithmetic_mean = cp.mean(noise_eigs, axis=1)
        geometric_mean = cp.exp(cp.mean(cp.log(cp.maximum(noise_eigs, 1e-12)), axis=1))
        ratio = geometric_mean / cp.maximum(arithmetic_mean, 1e-12)
        ratio = cp.maximum(ratio, 1e-12)
        mdl_scores[:, source_count] = (
            -snapshot_count * noise_count * cp.log(ratio)
            + 0.5 * source_count * (2 * dim - source_count) * log_snapshot_count
        )
    best_source_counts = cp.argmin(mdl_scores, axis=1).astype(cp.int32, copy=False)
    return cp.clip(best_source_counts, 0, dim - 1), safe_eigs, mdl_scores


def _quadratic_form_fft_grid(matrix, fft_size):
    matrix = np.asarray(matrix, dtype=np.complex128)
    rows, cols = matrix.shape
    if rows == 0 or cols == 0 or rows != cols:
        return np.empty((0,), dtype=np.float64)
    fft_size = max(1, int(fft_size))
    coeffs = np.zeros((fft_size,), dtype=np.complex128)
    for offset in range(-(rows - 1), rows):
        coeffs[offset % fft_size] += np.trace(matrix, offset=offset)
    values = np.fft.fft(coeffs)
    return np.maximum(np.real(values), 1e-12)


def _quadratic_form_fft_grid_batch_gpu(matrices, fft_size):
    matrices = cp.asarray(matrices, dtype=cp.complex128)
    batch_size, rows, cols = matrices.shape
    if batch_size == 0 or rows == 0 or cols == 0 or rows != cols:
        return cp.empty((batch_size, 0), dtype=cp.float64)
    fft_size = max(1, int(fft_size))
    coeffs = cp.zeros((batch_size, fft_size), dtype=cp.complex128)
    for offset in range(-(rows - 1), rows):
        diagonal = cp.diagonal(matrices, offset=offset, axis1=1, axis2=2)
        coeffs[:, offset % fft_size] += cp.sum(diagonal, axis=1)
    values = cp.fft.fft(coeffs, axis=1)
    return cp.maximum(cp.real(values), 1e-12)


def _trace_coeffs_from_matrix_batch_gpu(matrices):
    matrices = cp.asarray(matrices, dtype=cp.complex128)
    batch_size, rows, cols = matrices.shape
    if batch_size == 0 or rows == 0 or cols == 0 or rows != cols:
        return cp.empty((batch_size, 0), dtype=cp.complex128)
    coeffs = cp.zeros((batch_size, 2 * rows - 1), dtype=cp.complex128)
    base_idx = rows - 1
    for offset in range(-(rows - 1), rows):
        diagonal = cp.diagonal(matrices, offset=offset, axis1=1, axis2=2)
        coeffs[:, base_idx + offset] = cp.sum(diagonal, axis=1)
    return coeffs


def _limit_point_algorithm_rows_by_power(row_powers, candidate_indices, max_rows):
    candidate_indices = np.asarray(candidate_indices, dtype=np.int32).reshape(-1)
    if candidate_indices.size == 0:
        return candidate_indices
    max_rows = max(1, int(max_rows))
    if candidate_indices.size <= max_rows:
        return candidate_indices
    row_powers = np.asarray(row_powers, dtype=np.float64).reshape(-1)
    valid_indices = candidate_indices[(candidate_indices >= 0) & (candidate_indices < row_powers.shape[0])]
    if valid_indices.size == 0:
        return np.empty((0,), dtype=np.int32)
    order = np.argsort(row_powers[valid_indices])[::-1][:max_rows]
    return valid_indices[order].astype(np.int32, copy=False)


def _prepare_delay_superresolution_gpu_common(
    doppler_frequency_matrix,
    display_doppler_bins,
):
    if not USE_NVIDIA_GPU or cp is None or not _is_cupy_array(doppler_frequency_matrix):
        return None

    try:
        total_rows = int(doppler_frequency_matrix.shape[0])
        vector_len = int(doppler_frequency_matrix.shape[1])
        row_start, row_stop, row_step = _display_doppler_row_bounds(
            total_rows,
            display_doppler_bins,
            DISPLAY_DOWNSAMPLE,
        )
        display_rows = doppler_frequency_matrix[row_start:row_stop:row_step, :]
        row_count = int(display_rows.shape[0])
        if row_count <= 0:
            return None

        row_powers = cp.sum(cp.abs(display_rows) ** 2, axis=1)
        subarray_len = _select_superres_subarray_length(vector_len)
        if subarray_len <= 0:
            return None

        subarrays = cp.lib.stride_tricks.sliding_window_view(display_rows, subarray_len, axis=1)
        snapshot_count = int(subarrays.shape[1])
        if snapshot_count < 2:
            return None

        subarrays = cp.asarray(subarrays, dtype=cp.complex64)
        covariance_f = cp.einsum("rml,rmk->rlk", subarrays, cp.conjugate(subarrays)) / float(snapshot_count)
        reversal = cp.eye(subarray_len, dtype=cp.complex64)[:, ::-1]
        covariance_fb = 0.5 * (
            covariance_f + reversal[None, :, :] @ cp.conjugate(covariance_f) @ reversal[None, :, :]
        )
        trace_scale = cp.real(cp.trace(covariance_fb, axis1=1, axis2=2)) / max(1, subarray_len)
        trace_scale = cp.where(cp.isfinite(trace_scale) & (trace_scale > 0.0), trace_scale, 1.0)
        eye = cp.eye(subarray_len, dtype=cp.complex64)[None, :, :]
        covariance = covariance_fb + (SUPERRES_DIAGONAL_LOADING * trace_scale[:, None, None] * eye)
        finite_covariance = cp.all(cp.isfinite(covariance.reshape(row_count, -1)), axis=1)

        eigenvalues, eigenvectors = cp.linalg.eigh(covariance)
        order = cp.argsort(cp.real(eigenvalues), axis=1)[:, ::-1]
        eigenvalues_desc = cp.take_along_axis(cp.real(eigenvalues), order, axis=1)
        eigenvectors_desc = cp.take_along_axis(eigenvectors, order[:, None, :], axis=2)
        source_counts, _, _ = _estimate_mdl_source_count_batch_gpu(eigenvalues_desc, snapshot_count)
        valid_rows = finite_covariance & (source_counts > 0) & (source_counts < subarray_len)
        source_counts_cpu = cp.asnumpy(source_counts).astype(np.int32, copy=False)
        valid_rows_cpu = cp.asnumpy(valid_rows).astype(bool, copy=False)
        return {
            "display_rows": display_rows,
            "row_count": row_count,
            "vector_len": vector_len,
            "row_powers_cpu": cp.asnumpy(row_powers).astype(np.float64, copy=False),
            "subarray_len": subarray_len,
            "snapshot_count": snapshot_count,
            "covariance": covariance,
            "eigenvectors_desc": eigenvectors_desc,
            "source_counts_cpu": source_counts_cpu,
            "valid_rows_cpu": valid_rows_cpu,
        }
    except Exception:
        return None


def _delays_from_rootmusic_coeffs(coeffs, source_count, fft_size):
    coeffs = np.asarray(coeffs, dtype=np.complex128).reshape(-1)
    dim = (coeffs.size + 1) // 2
    if source_count <= 0 or dim <= 1 or coeffs.size == 0:
        return np.empty((0,), dtype=np.float64)
    if not np.any(np.abs(coeffs) > 1e-12):
        return np.empty((0,), dtype=np.float64)
    try:
        roots = np.roots(coeffs)
    except Exception:
        return np.empty((0,), dtype=np.float64)
    if roots.size == 0:
        return np.empty((0,), dtype=np.float64)

    inside_roots = roots[np.abs(roots) < 1.0 + 1e-6]
    if inside_roots.size == 0:
        inside_roots = roots
    order = np.argsort(np.abs(np.abs(inside_roots) - 1.0))
    chosen_delays = []
    for root in inside_roots[order]:
        delay_bin = float((-np.angle(root) * float(fft_size) / (2.0 * np.pi)) % float(fft_size))
        if any(abs(delay_bin - prev) < 0.5 for prev in chosen_delays):
            continue
        chosen_delays.append(delay_bin)
        if len(chosen_delays) >= int(source_count):
            break
    return np.asarray(chosen_delays, dtype=np.float64)


def _run_delay_superresolution_gpu_spectrum(
    precomputed,
    range_fft_size,
    display_range_bins,
    peak_threshold_db,
    processing_generation_snapshot=None,
):
    if precomputed is None:
        return None
    if delay_estimator_mode not in {DELAY_ESTIMATOR_MUSIC, DELAY_ESTIMATOR_CAPON}:
        return None

    try:
        if processing_generation_snapshot is not None and get_processing_generation() != int(
            processing_generation_snapshot
        ):
            return None
        row_count = int(precomputed["row_count"])
        vector_len = int(precomputed["vector_len"])
        subarray_len = int(precomputed["subarray_len"])
        covariance = precomputed["covariance"]
        eigenvectors_desc = precomputed["eigenvectors_desc"]
        source_counts_cpu = precomputed["source_counts_cpu"]
        valid_rows_cpu = precomputed["valid_rows_cpu"]

        spectrum_db_gpu = cp.full((row_count, display_range_bins), -cp.inf, dtype=cp.float32)
        for source_count in sorted(set(source_counts_cpu[valid_rows_cpu].tolist())):
            if int(source_count) <= 0 or int(source_count) >= subarray_len:
                continue
            if processing_generation_snapshot is not None and get_processing_generation() != int(
                processing_generation_snapshot
            ):
                return None
            group_indices_cpu = np.flatnonzero(valid_rows_cpu & (source_counts_cpu == int(source_count)))
            if group_indices_cpu.size == 0:
                continue
            group_indices_gpu = cp.asarray(group_indices_cpu, dtype=cp.int32)
            covariance_group = covariance[group_indices_gpu]
            if delay_estimator_mode == DELAY_ESTIMATOR_MUSIC:
                noise_subspace = eigenvectors_desc[group_indices_gpu][:, :, int(source_count) :]
                projector = noise_subspace @ cp.conjugate(cp.transpose(noise_subspace, (0, 2, 1)))
                denominator = _quadratic_form_fft_grid_batch_gpu(projector, range_fft_size)[
                    :, :display_range_bins
                ]
            else:
                inverse_covariance = cp.linalg.inv(covariance_group)
                denominator = _quadratic_form_fft_grid_batch_gpu(inverse_covariance, range_fft_size)[
                    :, :display_range_bins
                ]
            spectrum_group = 20.0 * cp.log10(1.0 / cp.maximum(denominator, 1e-12))
            spectrum_db_gpu[group_indices_gpu] = spectrum_group.astype(cp.float32, copy=False)

        spectrum_db = to_cpu_array(spectrum_db_gpu, dtype=np.float32)
        finite_mask = np.isfinite(spectrum_db)
        if np.any(finite_mask):
            peak_db = float(np.max(spectrum_db[finite_mask]))
            relative_db = np.where(finite_mask, spectrum_db - peak_db, -np.inf).astype(np.float32, copy=False)
            detection_mask = _build_local_max_mask_2d(relative_db) & (relative_db >= float(peak_threshold_db))
            candidate_points = np.argwhere(detection_mask)
            candidate_strengths = (
                relative_db[candidate_points[:, 0], candidate_points[:, 1]].astype(np.float32, copy=False)
                if candidate_points.size > 0
                else np.empty((0,), dtype=np.float32)
            )
            detected_points, detected_strengths_db = _limit_ranked_points(
                candidate_points.astype(np.int32, copy=False),
                candidate_strengths,
                SUPERRES_MAX_POINTS,
            )
            display_floor = min(-60.0, float(peak_threshold_db) - 24.0)
            display_image = np.where(finite_mask, np.maximum(relative_db, display_floor), display_floor)
            rd_display = display_image.astype(np.float32, copy=False)
            rd_levels = (float(display_floor), 0.0)
        else:
            detected_points = np.empty((0, 2), dtype=np.int32)
            detected_strengths_db = np.empty((0,), dtype=np.float32)
            rd_display = np.full((row_count, display_range_bins), -60.0, dtype=np.float32)
            rd_levels = (-60.0, 0.0)

        rows_detected = int(len(np.unique(detected_points[:, 0]))) if detected_points.size > 0 else 0
        source_counts_valid = source_counts_cpu[valid_rows_cpu]
        summary = {
            "mode": get_delay_estimator_label(),
            "rows_total": int(row_count),
            "rows_processed": int(np.count_nonzero(valid_rows_cpu)),
            "rows_skipped": int(row_count - np.count_nonzero(valid_rows_cpu)),
            "rows_detected": int(rows_detected),
            "source_count_max": int(np.max(source_counts_valid)) if source_counts_valid.size > 0 else 0,
            "source_count_mean": float(np.mean(source_counts_valid)) if source_counts_valid.size > 0 else 0.0,
            "threshold_db": float(peak_threshold_db),
            "subcarrier_count": int(vector_len),
            "compute_backend": "gpu-cupy",
        }
        return {
            "rd": rd_display,
            "rd_levels": rd_levels,
            "superres_rd": rd_display,
            "points": detected_points,
            "strengths_db": detected_strengths_db.astype(np.float32, copy=False),
            "summary": summary,
        }
    except Exception:
        return None


def _run_delay_superresolution_gpu_points(
    precomputed,
    range_fft_size,
    display_range_bins,
    peak_threshold_db,
    processing_generation_snapshot=None,
):
    if precomputed is None:
        return None
    if delay_estimator_mode not in {DELAY_ESTIMATOR_ROOTMUSIC, DELAY_ESTIMATOR_ESPRIT}:
        return None

    try:
        if processing_generation_snapshot is not None and get_processing_generation() != int(
            processing_generation_snapshot
        ):
            return None
        display_rows = precomputed["display_rows"]
        row_count = int(precomputed["row_count"])
        vector_len = int(precomputed["vector_len"])
        row_powers_cpu = precomputed["row_powers_cpu"]
        subarray_len = int(precomputed["subarray_len"])
        eigenvectors_desc = precomputed["eigenvectors_desc"]
        source_counts_cpu = precomputed["source_counts_cpu"]
        valid_rows_cpu = precomputed["valid_rows_cpu"]

        point_candidates = []
        point_strength_candidates = []
        total_cpu_rows_fetched = 0
        rows_capped = 0
        for source_count in sorted(set(source_counts_cpu[valid_rows_cpu].tolist())):
            if int(source_count) <= 0 or int(source_count) >= subarray_len:
                continue
            group_indices_cpu = np.flatnonzero(valid_rows_cpu & (source_counts_cpu == int(source_count)))
            if group_indices_cpu.size == 0:
                continue
            limited_group_indices_cpu = _limit_point_algorithm_rows_by_power(
                row_powers_cpu,
                group_indices_cpu,
                SUPERRES_POINT_MAX_ROWS_PER_K,
            )
            rows_capped += max(0, int(group_indices_cpu.size - limited_group_indices_cpu.size))
            group_indices_cpu = limited_group_indices_cpu
            if group_indices_cpu.size == 0:
                continue
            if processing_generation_snapshot is not None and get_processing_generation() != int(
                processing_generation_snapshot
            ):
                return None
            group_indices_gpu = cp.asarray(group_indices_cpu, dtype=cp.int32)
            candidate_row_indices = []
            candidate_delay_sets = []
            if delay_estimator_mode == DELAY_ESTIMATOR_ROOTMUSIC:
                noise_subspace = eigenvectors_desc[group_indices_gpu][:, :, int(source_count) :]
                coeffs_cpu = cp.asnumpy(
                    _trace_coeffs_from_matrix_batch_gpu(
                        noise_subspace @ cp.conjugate(cp.transpose(noise_subspace, (0, 2, 1)))
                    )
                ).astype(np.complex128, copy=False)
                for local_idx, coeffs in enumerate(coeffs_cpu):
                    delays = _delays_from_rootmusic_coeffs(coeffs, int(source_count), range_fft_size)
                    valid_delays = [
                        float(delay_value)
                        for delay_value in delays.tolist()
                        if np.isfinite(delay_value) and 0.0 <= delay_value < float(display_range_bins)
                    ]
                    if not valid_delays:
                        continue
                    candidate_row_indices.append(int(group_indices_cpu[local_idx]))
                    candidate_delay_sets.append(valid_delays)
            else:
                signal_subspaces_cpu = cp.asnumpy(
                    eigenvectors_desc[group_indices_gpu][:, :, : int(source_count)]
                ).astype(np.complex128, copy=False)
                for local_idx, signal_subspace in enumerate(signal_subspaces_cpu):
                    delays = _delays_from_esprit(signal_subspace, int(source_count), range_fft_size)
                    valid_delays = [
                        float(delay_value)
                        for delay_value in delays.tolist()
                        if np.isfinite(delay_value) and 0.0 <= delay_value < float(display_range_bins)
                    ]
                    if not valid_delays:
                        continue
                    candidate_row_indices.append(int(group_indices_cpu[local_idx]))
                    candidate_delay_sets.append(valid_delays)

            if not candidate_row_indices:
                continue

            candidate_row_indices = _limit_point_algorithm_rows_by_power(
                row_powers_cpu,
                np.asarray(candidate_row_indices, dtype=np.int32),
                SUPERRES_POINT_MAX_ROWS_PER_K,
            ).tolist()
            if not candidate_row_indices:
                continue
            if processing_generation_snapshot is not None and get_processing_generation() != int(
                processing_generation_snapshot
            ):
                return None
            allowed_rows = set(int(row_idx) for row_idx in candidate_row_indices)
            filtered_delay_sets = []
            for row_idx, delays in zip(
                [int(idx) for idx in np.asarray(group_indices_cpu, dtype=np.int32).tolist()],
                candidate_delay_sets,
            ):
                if row_idx in allowed_rows:
                    filtered_delay_sets.append((row_idx, delays))
            candidate_row_indices = [row_idx for row_idx, _ in filtered_delay_sets]
            candidate_delay_sets = [delays for _, delays in filtered_delay_sets]
            if not candidate_row_indices:
                continue
            needed_indices_gpu = cp.asarray(candidate_row_indices, dtype=cp.int32)
            row_vectors_cpu = cp.asnumpy(display_rows[needed_indices_gpu]).astype(np.complex64, copy=False)
            total_cpu_rows_fetched += int(len(candidate_row_indices))
            for row_idx_cpu, row_vector, delays in zip(
                candidate_row_indices, row_vectors_cpu, candidate_delay_sets
            ):
                if processing_generation_snapshot is not None and get_processing_generation() != int(
                    processing_generation_snapshot
                ):
                    return None
                strengths_db = _estimate_point_strengths(row_vector, delays, range_fft_size)
                for delay_value, strength_db in zip(delays, strengths_db.tolist()):
                    if not np.isfinite(strength_db):
                        continue
                    point_candidates.append(
                        (
                            int(row_idx_cpu),
                            int(np.clip(round(delay_value), 0, display_range_bins - 1)),
                        )
                    )
                    point_strength_candidates.append(float(strength_db))

        if point_candidates:
            points_arr = np.asarray(point_candidates, dtype=np.int32)
            strengths_arr = np.asarray(point_strength_candidates, dtype=np.float64)
            peak_strength_db = float(np.max(strengths_arr))
            relative_strengths = (strengths_arr - peak_strength_db).astype(np.float32, copy=False)
            keep_mask = relative_strengths >= float(peak_threshold_db)
            points_arr = points_arr[keep_mask]
            relative_strengths = relative_strengths[keep_mask]
            if points_arr.size > 0:
                unique_strengths = {}
                for point, strength_db in zip(points_arr.tolist(), relative_strengths.tolist()):
                    point_key = (int(point[0]), int(point[1]))
                    prev = unique_strengths.get(point_key)
                    if prev is None or float(strength_db) > prev:
                        unique_strengths[point_key] = float(strength_db)
                sorted_items = sorted(unique_strengths.items(), key=lambda item: item[1], reverse=True)
                points_arr = np.asarray([item[0] for item in sorted_items], dtype=np.int32)
                relative_strengths = np.asarray([item[1] for item in sorted_items], dtype=np.float32)
            detected_points, detected_strengths_db = _limit_ranked_points(
                points_arr,
                relative_strengths,
                SUPERRES_MAX_POINTS,
            )
        else:
            detected_points = np.empty((0, 2), dtype=np.int32)
            detected_strengths_db = np.empty((0,), dtype=np.float32)

        rows_detected = int(len(np.unique(detected_points[:, 0]))) if detected_points.size > 0 else 0
        source_counts_valid = source_counts_cpu[valid_rows_cpu]
        summary = {
            "mode": get_delay_estimator_label(),
            "rows_total": int(row_count),
            "rows_processed": int(np.count_nonzero(valid_rows_cpu)),
            "rows_skipped": int(row_count - np.count_nonzero(valid_rows_cpu)),
            "rows_detected": int(rows_detected),
            "source_count_max": int(np.max(source_counts_valid)) if source_counts_valid.size > 0 else 0,
            "source_count_mean": float(np.mean(source_counts_valid)) if source_counts_valid.size > 0 else 0.0,
            "threshold_db": float(peak_threshold_db),
            "subcarrier_count": int(vector_len),
            "compute_backend": "gpu-cupy-partial",
            "cpu_rows_fetched": int(total_cpu_rows_fetched),
            "rows_capped": int(rows_capped),
        }
        return {
            "rd": np.zeros((row_count, display_range_bins), dtype=np.float32),
            "rd_levels": (0.0, 1.0),
            "superres_rd": None,
            "points": detected_points,
            "strengths_db": detected_strengths_db.astype(np.float32, copy=False),
            "summary": summary,
        }
    except Exception:
        return None


def _delays_from_rootmusic(noise_projector, source_count, fft_size):
    noise_projector = np.asarray(noise_projector, dtype=np.complex128)
    dim = noise_projector.shape[0]
    if source_count <= 0 or dim <= 1:
        return np.empty((0,), dtype=np.float64)

    coeffs = np.asarray(
        [np.trace(noise_projector, offset=offset) for offset in range(-(dim - 1), dim)],
        dtype=np.complex128,
    )
    if not np.any(np.abs(coeffs) > 1e-12):
        return np.empty((0,), dtype=np.float64)

    try:
        roots = np.roots(coeffs)
    except Exception:
        return np.empty((0,), dtype=np.float64)
    if roots.size == 0:
        return np.empty((0,), dtype=np.float64)

    inside_roots = roots[np.abs(roots) < 1.0 + 1e-6]
    if inside_roots.size == 0:
        inside_roots = roots
    order = np.argsort(np.abs(np.abs(inside_roots) - 1.0))
    chosen_delays = []
    for root in inside_roots[order]:
        delay_bin = float((-np.angle(root) * float(fft_size) / (2.0 * np.pi)) % float(fft_size))
        if any(abs(delay_bin - prev) < 0.5 for prev in chosen_delays):
            continue
        chosen_delays.append(delay_bin)
        if len(chosen_delays) >= int(source_count):
            break
    return np.asarray(chosen_delays, dtype=np.float64)


def _delays_from_esprit(signal_subspace, source_count, fft_size):
    signal_subspace = np.asarray(signal_subspace, dtype=np.complex128)
    rows, cols = signal_subspace.shape
    if source_count <= 0 or rows < 2 or cols <= 0:
        return np.empty((0,), dtype=np.float64)

    upper = signal_subspace[:-1, :]
    lower = signal_subspace[1:, :]
    try:
        psi = np.linalg.pinv(upper) @ lower
        eigenvalues = np.linalg.eigvals(psi)
    except Exception:
        return np.empty((0,), dtype=np.float64)
    if eigenvalues.size == 0:
        return np.empty((0,), dtype=np.float64)

    order = np.argsort(np.abs(np.abs(eigenvalues) - 1.0))
    chosen_delays = []
    for eigenvalue in eigenvalues[order]:
        delay_bin = float((-np.angle(eigenvalue) * float(fft_size) / (2.0 * np.pi)) % float(fft_size))
        if any(abs(delay_bin - prev) < 0.5 for prev in chosen_delays):
            continue
        chosen_delays.append(delay_bin)
        if len(chosen_delays) >= int(source_count):
            break
    return np.asarray(chosen_delays, dtype=np.float64)


def _estimate_point_strengths(row_vector, delays, fft_size):
    row_vector = np.asarray(row_vector, dtype=np.complex128).reshape(-1)
    delays = np.asarray(delays, dtype=np.float64).reshape(-1)
    if row_vector.size == 0 or delays.size == 0:
        return np.empty((0,), dtype=np.float64)

    sample_idx = np.arange(row_vector.size, dtype=np.float64)
    steering = np.exp(
        -2j * np.pi * np.outer(sample_idx, delays.astype(np.float64)) / float(max(1, int(fft_size)))
    )
    try:
        coeffs, _, _, _ = np.linalg.lstsq(steering, row_vector, rcond=None)
        strengths = np.abs(coeffs)
    except Exception:
        strengths = np.abs(np.conjugate(steering).T @ row_vector) / max(1.0, float(row_vector.size))
    return 20.0 * np.log10(np.maximum(strengths, 1e-12))


def _limit_ranked_points(points, strengths_db, max_points):
    points = np.asarray(points, dtype=np.int32)
    strengths_db = np.asarray(strengths_db, dtype=np.float32)
    if points.size == 0 or strengths_db.size == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty((0,), dtype=np.float32)
    if points.shape[0] != strengths_db.shape[0]:
        limit = min(points.shape[0], strengths_db.shape[0])
        points = points[:limit]
        strengths_db = strengths_db[:limit]
    order = np.argsort(strengths_db)[::-1]
    if points.shape[0] > int(max_points):
        order = order[: int(max_points)]
    return points[order], strengths_db[order]


def run_delay_superresolution(
    doppler_frequency_matrix,
    range_fft_size,
    display_range_bins,
    display_doppler_bins,
    processing_generation_snapshot=None,
):
    display_range_bins = max(1, int(display_range_bins))
    display_doppler_bins = max(1, int(display_doppler_bins))
    range_fft_size = max(1, int(range_fft_size))
    peak_threshold_db = float(superres_peak_rel_threshold_db)

    if doppler_frequency_matrix is None:
        blank = np.zeros((display_doppler_bins, display_range_bins), dtype=np.float32)
        return {
            "rd": blank,
            "rd_levels": (0.0, 1.0),
            "superres_rd": None,
            "points": np.empty((0, 2), dtype=np.int32),
            "strengths_db": np.empty((0,), dtype=np.float32),
            "summary": {
                "mode": get_delay_estimator_label(),
                "rows_total": 0,
                "rows_processed": 0,
                "rows_skipped": 0,
                "rows_detected": 0,
                "source_count_max": 0,
                "source_count_mean": 0.0,
                "threshold_db": peak_threshold_db,
                "reason": "unsupported_frame_format",
            },
        }

    gpu_precomputed = _prepare_delay_superresolution_gpu_common(
        doppler_frequency_matrix,
        display_doppler_bins,
    )
    if gpu_precomputed is not None:
        gpu_result = _run_delay_superresolution_gpu_spectrum(
            gpu_precomputed,
            range_fft_size,
            display_range_bins,
            peak_threshold_db,
            processing_generation_snapshot=processing_generation_snapshot,
        )
        if gpu_result is not None:
            return gpu_result
        gpu_result = _run_delay_superresolution_gpu_points(
            gpu_precomputed,
            range_fft_size,
            display_range_bins,
            peak_threshold_db,
            processing_generation_snapshot=processing_generation_snapshot,
        )
        if gpu_result is not None:
            return gpu_result

    doppler_frequency_matrix = to_cpu_array(doppler_frequency_matrix, dtype=np.complex64)
    total_rows, vector_len = doppler_frequency_matrix.shape
    row_start, row_stop, row_step = _display_doppler_row_bounds(
        total_rows,
        display_doppler_bins,
        DISPLAY_DOWNSAMPLE,
    )
    display_rows = doppler_frequency_matrix[row_start:row_stop:row_step, :]
    if display_rows.size == 0:
        blank = np.zeros((0, display_range_bins), dtype=np.float32)
        return {
            "rd": blank,
            "rd_levels": (0.0, 1.0),
            "superres_rd": None,
            "points": np.empty((0, 2), dtype=np.int32),
            "strengths_db": np.empty((0,), dtype=np.float32),
            "summary": {
                "mode": get_delay_estimator_label(),
                "rows_total": 0,
                "rows_processed": 0,
                "rows_skipped": 0,
                "rows_detected": 0,
                "source_count_max": 0,
                "source_count_mean": 0.0,
                "threshold_db": peak_threshold_db,
                "reason": "empty_display_window",
            },
        }

    estimator = delay_estimator_mode
    uses_spectrum = delay_estimator_outputs_spectrum()
    spectrum_db = np.full((display_rows.shape[0], display_range_bins), -np.inf, dtype=np.float64)
    point_candidates = []
    point_strength_candidates = []
    source_counts = []
    row_powers = np.sum(np.abs(display_rows) ** 2, axis=1).astype(np.float64, copy=False)
    rows_processed = 0
    rows_skipped = 0
    rows_capped = 0

    point_mode_row_limit = min(int(display_rows.shape[0]), int(SUPERRES_POINT_MAX_ROWS))
    if not uses_spectrum and point_mode_row_limit > 0:
        row_priority = _limit_point_algorithm_rows_by_power(
            row_powers,
            np.arange(display_rows.shape[0], dtype=np.int32),
            point_mode_row_limit,
        )
        row_priority_set = set(int(row_idx) for row_idx in row_priority.tolist())
        rows_capped = max(0, int(display_rows.shape[0] - len(row_priority_set)))
    else:
        row_priority_set = None

    for row_idx, row_vector in enumerate(display_rows):
        if processing_generation_snapshot is not None and get_processing_generation() != int(
            processing_generation_snapshot
        ):
            return {
                "rd": np.zeros((0, display_range_bins), dtype=np.float32),
                "rd_levels": (0.0, 1.0),
                "superres_rd": None,
                "points": np.empty((0, 2), dtype=np.int32),
                "strengths_db": np.empty((0,), dtype=np.float32),
                "summary": {
                    "mode": get_delay_estimator_label(),
                    "rows_total": int(display_rows.shape[0]),
                    "rows_processed": 0,
                    "rows_skipped": int(display_rows.shape[0]),
                    "rows_detected": 0,
                    "source_count_max": 0,
                    "source_count_mean": 0.0,
                    "threshold_db": float(peak_threshold_db),
                    "subcarrier_count": int(vector_len),
                    "compute_backend": "cpu-cancelled",
                },
            }
        if row_priority_set is not None and int(row_idx) not in row_priority_set:
            rows_skipped += 1
            continue
        smoothed = _build_spatially_smoothed_covariance(row_vector)
        if smoothed is None:
            rows_skipped += 1
            continue

        covariance, subarray_len, snapshot_count = smoothed
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        except Exception:
            rows_skipped += 1
            continue

        order = np.argsort(np.real(eigenvalues))[::-1]
        eigenvalues = np.real(eigenvalues[order])
        eigenvectors = eigenvectors[:, order]
        source_count, _, _ = _estimate_mdl_source_count(eigenvalues, snapshot_count)
        if source_count <= 0 or source_count >= subarray_len:
            rows_skipped += 1
            continue

        signal_subspace = eigenvectors[:, :source_count]
        noise_subspace = eigenvectors[:, source_count:]
        rows_processed += 1
        source_counts.append(int(source_count))

        if estimator == DELAY_ESTIMATOR_MUSIC:
            noise_projector = noise_subspace @ np.conjugate(noise_subspace).T
            denominator = _quadratic_form_fft_grid(noise_projector, range_fft_size)[:display_range_bins]
            spectrum_db[row_idx, :] = 20.0 * np.log10(1.0 / np.maximum(denominator, 1e-12))
        elif estimator == DELAY_ESTIMATOR_CAPON:
            try:
                inverse_covariance = np.linalg.pinv(covariance)
            except Exception:
                rows_skipped += 1
                rows_processed = max(0, rows_processed - 1)
                if source_counts:
                    source_counts.pop()
                continue
            denominator = _quadratic_form_fft_grid(inverse_covariance, range_fft_size)[:display_range_bins]
            spectrum_db[row_idx, :] = 20.0 * np.log10(1.0 / np.maximum(denominator, 1e-12))
        elif estimator == DELAY_ESTIMATOR_ROOTMUSIC:
            noise_projector = noise_subspace @ np.conjugate(noise_subspace).T
            delays = _delays_from_rootmusic(noise_projector, source_count, range_fft_size)
            strengths_db = _estimate_point_strengths(row_vector, delays, range_fft_size)
            for delay_value, strength_db in zip(delays.tolist(), strengths_db.tolist()):
                if not np.isfinite(delay_value) or not np.isfinite(strength_db):
                    continue
                if delay_value < 0.0 or delay_value >= float(display_range_bins):
                    continue
                point_candidates.append(
                    (int(row_idx), int(np.clip(round(delay_value), 0, display_range_bins - 1)))
                )
                point_strength_candidates.append(float(strength_db))
        elif estimator == DELAY_ESTIMATOR_ESPRIT:
            delays = _delays_from_esprit(signal_subspace, source_count, range_fft_size)
            strengths_db = _estimate_point_strengths(row_vector, delays, range_fft_size)
            for delay_value, strength_db in zip(delays.tolist(), strengths_db.tolist()):
                if not np.isfinite(delay_value) or not np.isfinite(strength_db):
                    continue
                if delay_value < 0.0 or delay_value >= float(display_range_bins):
                    continue
                point_candidates.append(
                    (int(row_idx), int(np.clip(round(delay_value), 0, display_range_bins - 1)))
                )
                point_strength_candidates.append(float(strength_db))

    detected_points = np.empty((0, 2), dtype=np.int32)
    detected_strengths_db = np.empty((0,), dtype=np.float32)
    rd_levels = (0.0, 1.0)
    superres_rd = None

    if uses_spectrum:
        finite_mask = np.isfinite(spectrum_db)
        if np.any(finite_mask):
            peak_db = float(np.max(spectrum_db[finite_mask]))
            relative_db = np.where(finite_mask, spectrum_db - peak_db, -np.inf)
            detection_mask = _build_local_max_mask_2d(relative_db) & (relative_db >= peak_threshold_db)
            candidate_points = np.argwhere(detection_mask)
            candidate_strengths = (
                relative_db[candidate_points[:, 0], candidate_points[:, 1]].astype(np.float32, copy=False)
                if candidate_points.size > 0
                else np.empty((0,), dtype=np.float32)
            )
            detected_points, detected_strengths_db = _limit_ranked_points(
                candidate_points.astype(np.int32, copy=False),
                candidate_strengths,
                SUPERRES_MAX_POINTS,
            )
            display_floor = min(-60.0, peak_threshold_db - 24.0)
            display_image = np.where(finite_mask, np.maximum(relative_db, display_floor), display_floor)
            superres_rd = display_image.astype(np.float32, copy=False)
            rd_levels = (float(display_floor), 0.0)
        else:
            superres_rd = np.full((display_rows.shape[0], display_range_bins), -60.0, dtype=np.float32)
            rd_levels = (-60.0, 0.0)
        rd_display = np.asarray(superres_rd, dtype=np.float32)
    else:
        if point_candidates:
            points_arr = np.asarray(point_candidates, dtype=np.int32)
            strengths_arr = np.asarray(point_strength_candidates, dtype=np.float64)
            peak_strength_db = float(np.max(strengths_arr))
            relative_strengths = (strengths_arr - peak_strength_db).astype(np.float32, copy=False)
            keep_mask = relative_strengths >= float(peak_threshold_db)
            points_arr = points_arr[keep_mask]
            relative_strengths = relative_strengths[keep_mask]
            if points_arr.size > 0:
                unique_strengths = {}
                for point, strength_db in zip(points_arr.tolist(), relative_strengths.tolist()):
                    point_key = (int(point[0]), int(point[1]))
                    prev = unique_strengths.get(point_key)
                    if prev is None or float(strength_db) > prev:
                        unique_strengths[point_key] = float(strength_db)
                sorted_items = sorted(unique_strengths.items(), key=lambda item: item[1], reverse=True)
                points_arr = np.asarray([item[0] for item in sorted_items], dtype=np.int32)
                relative_strengths = np.asarray([item[1] for item in sorted_items], dtype=np.float32)
            detected_points, detected_strengths_db = _limit_ranked_points(
                points_arr,
                relative_strengths,
                SUPERRES_MAX_POINTS,
            )
        rd_display = np.zeros((display_rows.shape[0], display_range_bins), dtype=np.float32)
        rd_levels = (0.0, 1.0)

    rows_detected = int(len(np.unique(detected_points[:, 0]))) if detected_points.size > 0 else 0
    summary = {
        "mode": get_delay_estimator_label(),
        "rows_total": int(display_rows.shape[0]),
        "rows_processed": int(rows_processed),
        "rows_skipped": int(rows_skipped),
        "rows_detected": int(rows_detected),
        "source_count_max": int(max(source_counts)) if source_counts else 0,
        "source_count_mean": float(np.mean(source_counts)) if source_counts else 0.0,
        "threshold_db": float(peak_threshold_db),
        "subcarrier_count": int(vector_len),
        "compute_backend": "cpu",
        "rows_capped": int(rows_capped),
    }
    return {
        "rd": rd_display.astype(np.float32, copy=False),
        "rd_levels": rd_levels,
        "superres_rd": None if superres_rd is None else np.asarray(superres_rd, dtype=np.float32),
        "points": detected_points,
        "strengths_db": detected_strengths_db.astype(np.float32, copy=False),
        "summary": summary,
    }


def accumulate_bistatic_gates(channel_range_time_views, micro_bin):
    updated_channels = []
    for ch_idx, range_time_view in channel_range_time_views:
        if range_time_view is None or getattr(range_time_view, "size", 0) == 0:
            continue
        range_idx = min(selected_range_bin, range_time_view.shape[1] - 1)
        signal_slice = to_cpu_array(range_time_view[:, range_idx], dtype=np.complex64)
        with CHANNELS[ch_idx].micro_lock:
            if micro_bin is not None and micro_bin != selected_range_bin:
                continue
            CHANNELS[ch_idx].micro_doppler_buffer.extend(signal_slice)
        updated_channels.append(ch_idx)
    return updated_channels


def _batched_micro_doppler_stft(
    signal_batch,
    fs=1.0,
    nperseg=MICRO_DOPPLER_STFT_NPERSEG,
    noverlap=MICRO_DOPPLER_STFT_NOVERLAP,
    nfft=MICRO_DOPPLER_STFT_NFFT,
    display_norms=None,
):
    signal_batch = np.asarray(signal_batch, dtype=np.complex64)
    if signal_batch.ndim != 2:
        raise ValueError("signal_batch must be 2D: channels x time")
    batch_size, signal_len = signal_batch.shape
    step = nperseg - noverlap
    if step <= 0:
        raise ValueError("STFT step must be positive")
    n_frames = 1 + max(0, (signal_len - nperseg) // step)
    if n_frames <= 0:
        return None, None, None

    window = np.hamming(nperseg).astype(np.float32)
    Zxx = np.empty((batch_size, nfft, n_frames), dtype=np.complex64)
    for frame_idx in range(n_frames):
        start = frame_idx * step
        seg = signal_batch[:, start : start + nperseg]
        if seg.shape[1] < nperseg:
            padded_seg = np.zeros((batch_size, nperseg), dtype=np.complex64)
            padded_seg[:, : seg.shape[1]] = seg
            seg = padded_seg
        buf = np.zeros((batch_size, nfft), dtype=np.complex64)
        buf[:, :nperseg] = seg * window[None, :]
        Zxx[:, :, frame_idx] = np.fft.fft(buf, axis=1)

    f = np.fft.fftfreq(nfft, d=1.0 / fs)
    t = (np.arange(n_frames) * step) / fs
    magnitude = np.abs(Zxx).astype(np.float64, copy=False)
    if display_norms is None:
        norm_view = 1.0
    else:
        norm_arr = np.asarray(display_norms, dtype=np.float64)
        if norm_arr.ndim == 0:
            norm_view = max(float(norm_arr), 1e-12)
        else:
            if norm_arr.shape[0] != batch_size:
                raise ValueError("display_norms length must match the signal batch size")
            norm_view = np.maximum(norm_arr.reshape(batch_size, 1, 1), 1e-12)
    Pxx_db = 20.0 * np.log10(magnitude / norm_view + 1e-12)
    Pxx_db_shifted = np.fft.fftshift(Pxx_db, axes=1)
    f_shifted = np.fft.fftshift(f)
    f_idx = (f_shifted > -0.5) & (f_shifted < 0.5)
    return f_shifted[f_idx], t, Pxx_db_shifted[:, f_idx, :].astype(np.float32, copy=False)


def calculate_micro_doppler_batch(channel_indices):
    if not channel_indices:
        return {}

    min_len = None
    for ch_idx in channel_indices:
        with CHANNELS[ch_idx].micro_lock:
            buf_len = len(CHANNELS[ch_idx].micro_doppler_buffer)
        if buf_len < MICRO_DOPPLER_STFT_NPERSEG:
            continue
        min_len = buf_len if min_len is None else min(min_len, buf_len)

    if min_len is None or min_len < MICRO_DOPPLER_STFT_NPERSEG:
        return {}

    eligible_channels = []
    signal_batch = []
    display_norms = []
    for ch_idx in channel_indices:
        with CHANNELS[ch_idx].micro_lock:
            if len(CHANNELS[ch_idx].micro_doppler_buffer) < min_len:
                continue
            signal = np.asarray(list(CHANNELS[ch_idx].micro_doppler_buffer)[-min_len:], dtype=np.complex64)
        eligible_channels.append(ch_idx)
        signal_batch.append(signal)
        display_norms.append(
            get_micro_doppler_display_amplitude_norm(
                get_viewer_params(CHANNELS[ch_idx]),
                MICRO_DOPPLER_STFT_NPERSEG,
            )
        )

    if not eligible_channels:
        return {}

    f, t, Pxx_batch = _batched_micro_doppler_stft(
        np.stack(signal_batch, axis=0),
        nperseg=MICRO_DOPPLER_STFT_NPERSEG,
        noverlap=MICRO_DOPPLER_STFT_NOVERLAP,
        nfft=session.md_fft_size,
        display_norms=np.asarray(display_norms, dtype=np.float64),
    )
    if Pxx_batch is None:
        return {}

    x0 = float(t[0]) if len(t) > 0 else 0.0
    x1 = float(t[-1]) if len(t) > 1 else (x0 + 1.0)
    y0 = float(f[0]) if len(f) > 0 else -0.5
    y1 = float(f[-1]) if len(f) > 1 else (y0 + 1.0)
    md_extent = [x0, x1, y0, y1]

    outputs = {}
    for batch_idx, ch_idx in enumerate(eligible_channels):
        outputs[ch_idx] = (f, t, Pxx_batch[batch_idx], md_extent)
    return outputs


def _finalize_channel_result(
    ch,
    frame_id,
    raw_frame,
    viewer_params,
    rd_spectrum,
    rd_complex,
    t_start,
):
    display_range_bins = get_display_range_bin_limit()
    display_doppler_bins = get_display_doppler_bin_limit()
    raw_rows = max(1, int(viewer_params.active_rows))
    raw_cols = max(1, int(viewer_params.active_cols))
    range_fft_size = max(raw_cols, get_processing_range_fft_size())
    doppler_fft_size = max(raw_rows, get_processing_doppler_fft_size())
    detector_mode = "local_clean"

    rd_complex_plot, _, _, _ = build_detection_views(
        rd_complex,
        display_range_bins,
        display_doppler_bins,
        DISPLAY_DOWNSAMPLE,
    )

    cfar_points = np.empty((0, 2), dtype=np.int32)
    cfar_hits = 0
    cfar_shown_hits = 0
    cfar_backend = "off"
    cfar_stats = None
    rd_spectrum_plot = rd_spectrum[:0, :0]
    rd_spectrum_plot_cpu = np.empty((0, 0), dtype=np.float32)
    target_clusters = []
    detected_points = np.empty((0, 2), dtype=np.int32)
    detected_strengths_db = np.empty((0,), dtype=np.float32)
    detected_targets = []
    detector_summary = None
    rd_levels = None
    superres_rd = None
    clean_component_points = np.empty((0, 2), dtype=np.int32)
    clean_component_strength_db = np.empty((0,), dtype=np.float32)
    if delay_estimator_uses_superres():
        detector_mode = f"delay_superres_{delay_estimator_mode}"
        processing_generation_snapshot = get_processing_generation()
        try:
            doppler_frequency_matrix = process_doppler_frequency_input(
                raw_frame, viewer_params, processing_options()
            )
            superres_result = run_delay_superresolution(
                doppler_frequency_matrix,
                range_fft_size,
                display_range_bins,
                display_doppler_bins,
                processing_generation_snapshot=processing_generation_snapshot,
            )
        except Exception as exc:
            print(f"[CH{ch.ch_id + 1}] Delay superresolution error: {exc}")
            superres_result = {
                "rd": np.zeros(
                    (min(display_doppler_bins, doppler_fft_size), display_range_bins), dtype=np.float32
                ),
                "rd_levels": (0.0, 1.0),
                "superres_rd": None,
                "points": np.empty((0, 2), dtype=np.int32),
                "strengths_db": np.empty((0,), dtype=np.float32),
                "summary": {
                    "mode": get_delay_estimator_label(),
                    "rows_total": 0,
                    "rows_processed": 0,
                    "rows_skipped": 0,
                    "rows_detected": 0,
                    "source_count_max": 0,
                    "source_count_mean": 0.0,
                    "threshold_db": float(superres_peak_rel_threshold_db),
                    "reason": str(exc),
                },
            }

        rd_spectrum_plot_cpu = np.asarray(superres_result.get("rd"), dtype=np.float32)
        rd_levels = superres_result.get("rd_levels")
        superres_rd = superres_result.get("superres_rd")
        detected_points = np.asarray(superres_result.get("points"), dtype=np.int32)
        detected_strengths_db = np.asarray(superres_result.get("strengths_db"), dtype=np.float32)
        detector_summary = dict(superres_result.get("summary") or {})
        detector_summary["mode"] = get_delay_estimator_label()
        cfar_points = detected_points
        cfar_hits = int(detected_points.shape[0])
        cfar_shown_hits = int(detected_points.shape[0])
        cfar_backend = delay_estimator_mode
        cfar_stats = detector_summary
        target_clusters = build_direct_targets(
            detected_points,
            rd_spectrum_plot_cpu,
            point_strengths_db=detected_strengths_db,
        )
        detected_targets = list(target_clusters)
    elif local_detector_mode == LOCAL_DETECTOR_OS_CFAR:
        detector_mode = "local_os_cfar"
        os_pad_rows = max(0, int(cfar_train_doppler)) + max(0, int(cfar_guard_doppler))
        os_pad_cols = max(0, int(cfar_train_range)) + max(0, int(cfar_guard_range))
        rd_spectrum_plot, rd_spectrum_os, cfar_row_offset, cfar_col_offset = build_detection_views(
            rd_spectrum,
            display_range_bins,
            display_doppler_bins,
            DISPLAY_DOWNSAMPLE,
            pad_doppler_bins=os_pad_rows,
            pad_range_bins=os_pad_cols,
        )
        rd_spectrum_plot_cpu = to_cpu_array(rd_spectrum_plot, dtype=np.float32)
        rd_spectrum_os_cpu = to_cpu_array(rd_spectrum_os, dtype=np.float32)
        if cfar_enabled and rd_spectrum_plot.size > 0:
            cfar_points, cfar_hits, cfar_shown_hits, cfar_backend, cfar_stats = run_os_cfar_2d(
                rd_spectrum_os_cpu,
                active_row_start=cfar_row_offset,
                active_row_stop=cfar_row_offset + rd_spectrum_plot_cpu.shape[0],
                active_col_start=cfar_col_offset,
                active_col_stop=cfar_col_offset + rd_spectrum_plot_cpu.shape[1],
                dc_center_row=cfar_row_offset + (rd_spectrum_plot_cpu.shape[0] // 2),
            )
            if cfar_points.size > 0:
                cfar_points = cfar_points - np.array([cfar_row_offset, cfar_col_offset], dtype=np.int32)
                in_bounds = (
                    (cfar_points[:, 0] >= 0)
                    & (cfar_points[:, 0] < rd_spectrum_plot_cpu.shape[0])
                    & (cfar_points[:, 1] >= 0)
                    & (cfar_points[:, 1] < rd_spectrum_plot_cpu.shape[1])
                )
                cfar_points = cfar_points[in_bounds]
                cfar_shown_hits = int(cfar_points.shape[0])
    else:
        clean_params = get_local_clean_params()
        clean_range_window = enable_range_window and not local_clean_disables_windows()
        clean_doppler_window = enable_doppler_window and not local_clean_disables_windows()
        clean_pad_rows, clean_pad_cols = estimate_clean_padding(
            raw_rows=raw_rows,
            raw_cols=raw_cols,
            range_fft_size=range_fft_size,
            doppler_fft_size=doppler_fft_size,
            downsample=DISPLAY_DOWNSAMPLE,
            enable_range_window=clean_range_window,
            enable_doppler_window=clean_doppler_window,
            params=clean_params,
        )

        rd_spectrum_plot, _, cfar_row_offset, cfar_col_offset = build_detection_views(
            rd_spectrum,
            display_range_bins,
            display_doppler_bins,
            DISPLAY_DOWNSAMPLE,
            pad_doppler_bins=clean_pad_rows,
            pad_range_bins=clean_pad_cols,
        )
        _, rd_complex_clean, _, _ = build_detection_views(
            rd_complex,
            display_range_bins,
            display_doppler_bins,
            DISPLAY_DOWNSAMPLE,
            pad_doppler_bins=clean_pad_rows,
            pad_range_bins=clean_pad_cols,
        )
        rd_spectrum_plot_cpu = to_cpu_array(rd_spectrum_plot, dtype=np.float32)
        rd_complex_clean_cpu = to_cpu_array(rd_complex_clean, dtype=np.complex64)

        if cfar_enabled and rd_spectrum_plot.size > 0:
            (
                clean_component_points,
                clean_component_strength_db,
                cfar_hits,
                cfar_shown_hits,
                cfar_backend,
                cfar_stats,
            ) = run_local_psf_clean(
                rd_complex_clean_cpu,
                clean_params,
                raw_rows=raw_rows,
                raw_cols=raw_cols,
                range_fft_size=range_fft_size,
                doppler_fft_size=doppler_fft_size,
                downsample=DISPLAY_DOWNSAMPLE,
                enable_range_window=clean_range_window,
                enable_doppler_window=clean_doppler_window,
                active_row_start=cfar_row_offset,
                active_row_stop=cfar_row_offset + rd_spectrum_plot_cpu.shape[0],
                active_col_start=cfar_col_offset,
                active_col_stop=cfar_col_offset + rd_spectrum_plot_cpu.shape[1],
                dc_center_row=cfar_row_offset + (rd_spectrum_plot_cpu.shape[0] // 2),
            )
            if clean_component_points.size > 0:
                clean_component_points = clean_component_points - np.array(
                    [cfar_row_offset, cfar_col_offset],
                    dtype=np.int32,
                )
                in_bounds = (
                    (clean_component_points[:, 0] >= 0)
                    & (clean_component_points[:, 0] < rd_spectrum_plot_cpu.shape[0])
                    & (clean_component_points[:, 1] >= 0)
                    & (clean_component_points[:, 1] < rd_spectrum_plot_cpu.shape[1])
                )
                clean_component_points = clean_component_points[in_bounds]
                clean_component_strength_db = clean_component_strength_db[in_bounds]
        cfar_points = clean_component_points
        cfar_shown_hits = int(cfar_points.shape[0])

    rd_complex_plot_cpu = to_cpu_array(rd_complex_plot, dtype=np.complex64)
    if detector_mode == "local_os_cfar":
        if cfar_points.size > 0:
            target_clusters = cluster_detected_targets(cfar_points, rd_spectrum_plot_cpu)
    elif clean_component_points.size > 0:
        target_clusters = build_direct_targets(
            clean_component_points,
            rd_spectrum_plot_cpu,
            point_strengths_db=clean_component_strength_db,
        )
    elif delay_estimator_uses_superres():
        target_clusters = detected_targets

    cluster_points = shared_cluster_peak_points(target_clusters)
    if not delay_estimator_uses_superres():
        detected_points = np.asarray(cfar_points, dtype=np.int32)
        detected_targets = list(target_clusters)
        detector_summary = {
            "mode": get_local_detector_label(),
            "enabled": bool(cfar_enabled),
            "backend": cfar_backend,
            "raw_hits": int(cfar_hits),
            "shown_hits": int(cfar_shown_hits),
        }
        if isinstance(cfar_stats, dict):
            detector_summary.update(cfar_stats)

    dsp_time = time.time() - t_start

    result = {
        "ch_id": ch.ch_id,
        "frame_id": int(frame_id),
        "raw": raw_frame,
        "rd": rd_spectrum_plot_cpu,
        "rd_levels": rd_levels,
        "rd_complex": rd_complex_plot_cpu,
        "superres_rd": superres_rd,
        "delay_estimator_mode": delay_estimator_mode,
        "detected_points": detected_points,
        "detected_strengths_db": detected_strengths_db,
        "detected_targets": detected_targets,
        "cluster_points": cluster_points,
        "detector_summary": detector_summary,
        "cfar_points": cfar_points,
        "cfar_hits": cfar_hits,
        "cfar_shown_hits": cfar_shown_hits,
        "cfar_backend": cfar_backend,
        "cfar_stats": cfar_stats,
        "detector_mode": detector_mode,
        "target_clusters": target_clusters,
        "dsp_time": dsp_time,
        "viewer_params": viewer_params,
        "range_fft_size": (
            viewer_params.range_fft_size if viewer_params.is_dense_range_doppler() else range_fft_size
        ),
        "doppler_fft_size": (
            viewer_params.doppler_fft_size if viewer_params.is_dense_range_doppler() else doppler_fft_size
        ),
        "source_doppler_rows": rd_spectrum.shape[0],
        "display_doppler_bins": display_doppler_bins,
        "display_downsample": DISPLAY_DOWNSAMPLE,
        "display_range_downsample": 1 if delay_estimator_uses_superres() else DISPLAY_DOWNSAMPLE,
    }

    return result


def dsp_worker():
    print("DSP Worker started (aggregate-frame synchronized)")

    next_plot = 0.0
    while session.running:
        # The simulator runs independently. Avoid transforming frames the
        # display cannot draw. Micro-Doppler needs every slow-time sample.
        pace = bool(args.sim_config and not show_micro_doppler)
        if pace:
            time.sleep(max(0.0, next_plot - time.monotonic()))
        latest_bundle = None
        superseded_bundles = 0
        while True:
            try:
                incoming = session.aggregate_frame_queue.get_nowait()
                if latest_bundle is not None:
                    superseded_bundles += 1
                latest_bundle = incoming
            except Empty:
                break
            except Exception:
                break

        if superseded_bundles > 0 and not pace:
            _warn_drop(
                "dsp_superseded_aggregate",
                superseded_bundles,
                "DSP worker superseded %d queued aggregate sensing frames with the latest frame",
                superseded_bundles,
            )

        if latest_bundle is None:
            time.sleep(0.001)
            continue

        if pace:
            next_plot = time.monotonic() + DISPLAY_TIMER_INTERVAL_MS * 0.001
        frame_id, raw_frames = latest_bundle
        bundle_results = [None] * len(CHANNELS)
        bundle_rd_complex = [None] * len(CHANNELS)
        if isinstance(raw_frames, backend_frames.BackendBundle):
            grid = session.backend_grid
            view = (get_display_range_bin_limit(), get_display_doppler_bin_limit())
            try:
                for idx in raw_frames.frames:
                    if idx >= len(bundle_results):
                        continue
                    result = backend_frames.display_frame(
                        raw_frames,
                        frame_id,
                        idx,
                        *view,
                        requested=grid,
                    )
                    bundle_results[idx] = result
                    bundle_rd_complex[idx] = result["rd_complex"]
            except (ValueError, IndexError, KeyError) as exc:
                LOGGER.warning("Dropped backend frame %s: %s", frame_id, exc)
                continue
            _publish_results(frame_id, bundle_results, bundle_rd_complex)
            continue
        viewer_params = get_viewer_params(CHANNELS[0]) if CHANNELS else PENDING_VIEWER_PARAMS
        active_frames = [
            (ch_idx, raw_frame)
            for ch_idx, raw_frame in enumerate(raw_frames)
            if raw_frame is not None and ch_idx < len(CHANNELS)
        ]
        batch_t_start = time.time()

        if backend_stream_unsupported(viewer_params):
            warn_unsupported_backend_payload("[DSP]", "aggregate sensing frame", frame_id)
            continue

        try:
            options = processing_options()
            batch_outputs = process_range_doppler_batch(
                active_frames,
                viewer_params,
                options,
            )
        except Exception as e:
            print(f"[DSP] Batched range-doppler processing error: {e}")
            import traceback

            traceback.print_exc()
            batch_outputs = {}

        for ch_idx, raw_frame in active_frames:
            if ch_idx not in batch_outputs:
                LOGGER.warning(
                    "DSP produced no output for CH%d aggregate frame %d; dropping channel frame",
                    ch_idx + 1,
                    frame_id,
                )
                continue
            ch = CHANNELS[ch_idx]
            if IS_BI_MODE:
                previous = getattr(ch, "last_micro_frame_symbol", None)
                if sensing_history_discontinuous(
                    viewer_params,
                    previous,
                    int(frame_id),
                    getattr(ch, "last_micro_frame_decimation", 1),
                ):
                    ch.micro_doppler_buffer.clear()
                ch.last_micro_frame_symbol = int(frame_id)
                ch.last_micro_frame_decimation = viewer_params.frame_decimation
            rd_spectrum, _, rd_complex = batch_outputs[ch_idx]
            try:
                result = _finalize_channel_result(
                    ch,
                    frame_id,
                    raw_frame,
                    viewer_params,
                    rd_spectrum,
                    rd_complex,
                    batch_t_start,
                )
                bundle_results[ch_idx] = result
                bundle_rd_complex[ch_idx] = result.get("rd_complex")
            except Exception as e:
                LOGGER.warning(
                    "CH%d dropped aggregate frame %d after DSP finalization failed: %s",
                    ch.ch_id + 1,
                    frame_id,
                    e,
                )
                print(f"[CH{ch.ch_id + 1}] DSP Worker Error: {e}")
                import traceback

                traceback.print_exc()

        if IS_BI_MODE and show_micro_doppler and batch_outputs:
            updated_channels = accumulate_bistatic_gates(
                [
                    (ch_idx, batch_outputs[ch_idx].range_time)
                    for ch_idx, _ in active_frames
                    if ch_idx in batch_outputs and bundle_results[ch_idx] is not None
                ],
                micro_bin=options.micro_bin,
            )
            md_outputs = calculate_micro_doppler_batch(updated_channels)
            for ch_idx, md_result in md_outputs.items():
                if ch_idx >= len(bundle_results) or bundle_results[ch_idx] is None:
                    continue
                _, _, Pxx, md_extent = md_result
                bundle_results[ch_idx]["md"] = Pxx
                bundle_results[ch_idx]["md_extent"] = md_extent

        _publish_results(frame_id, bundle_results, bundle_rd_complex)


def _publish_results(frame_id, bundle_results, bundle_rd_complex):
    global latest_phase_bundle_frame_id, latest_phase_bundle_rd_complex
    if all(rd is not None for rd in bundle_rd_complex[: len(CHANNELS)]):
        with phase_bundle_lock:
            latest_phase_bundle_frame_id = int(frame_id)
            latest_phase_bundle_rd_complex = bundle_rd_complex

    for ch_idx, result in enumerate(bundle_results):
        if result is None or ch_idx >= len(CHANNELS):
            continue
        _queue_display_frame(CHANNELS[ch_idx], result)


# ====== Command Functions ======
def send_alignment_command(val):
    target = _current_control_channel_id()
    if target is None:
        return
    if IS_BI_MODE:
        send_shared_control_command(b"ALGN", int(val))
        return
    # Select the logical sensing channel before applying alignment.
    send_control_command(b"ALCH", int(target), target)
    send_control_command(b"ALGN", int(val), target)


def send_strd_command(val):
    try:
        ref_idx = _current_control_channel_id()
        if ref_idx is None:
            return
        strd_limit = get_viewer_params(CHANNELS[ref_idx]).max_strd_value()
        strd_val = max(1, min(strd_limit, int(val)))
        send_shared_control_command(b"STRD", strd_val)
        request_shared_viewer_params()
    except ValueError:
        print(f"Invalid STRD value: {val}")


def send_mti_command(enabled):
    send_shared_control_command(b"MTI ", 1 if enabled else 0)


def send_tx_gain_command(val):
    if IS_BI_MODE:
        print("TX gain control is not available for bistatic UE sensing.")
        return
    try:
        gain_db = float(val)
        gain_x10 = int(round(gain_db * 10.0))
        send_shared_control_command(b"TXGN", gain_x10)
        print(f"Requested shared TX gain: {gain_db:.1f} dB")
    except ValueError:
        print(f"Invalid TX gain value: {val}")


def send_rx_gain_command(val):
    if IS_BI_MODE:
        print("RX gain control is not available for bistatic UE sensing.")
        return
    target = _current_control_channel_id()
    if target is None:
        return
    try:
        gain_db = float(val)
        gain_x10 = int(round(gain_db * 10.0))
        # Select target sensing channel in BS, then apply RX gain.
        send_control_command(b"ALCH", int(target), target)
        send_control_command(b"RXGN", gain_x10, target)
        print(f"Requested RX gain: {gain_db:.1f} dB (CH{target + 1})")
    except ValueError:
        print(f"Invalid RX gain value: {val}")


def send_system_response_calibration_command():
    target = _current_control_channel_id()
    if target is None:
        return
    if IS_BI_MODE:
        send_shared_control_command(CALIBRATE_SYSTEM_RESPONSE_COMMAND, 0)
        print(
            "Requested bistatic Hsys calibration. Keep RF TX/RX directly connected until backend reports completion."
        )
        return
    send_control_command(b"ALCH", int(target), target)
    send_control_command(CALIBRATE_SYSTEM_RESPONSE_COMMAND, 0, target)
    print("Requested Hsys calibration. Keep RF TX/RX directly connected until backend reports completion.")


# ====== MainWindow with PyQt6 + PyQtGraph ======
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            args.title
            or (f"OpenISAC · {BACKEND_ROLE} Backend sensing" if args.backend else VIEWER_CONFIG.title)
        )
        self.md_controls = None
        if args.sim_config:
            self.resize(1140, self._fit_height_to_screen(735))
        else:
            self.resize(1600, self._fit_height_to_screen(900))
        self._control_panel_base_width = self._scale_px(720)
        self._control_panel_min_width = self._scale_px(560)
        self._control_panel_max_width = self._scale_px(860)
        self._control_panel_width = self._control_panel_base_width
        self._status_label_text_width = self._control_panel_width - self._scale_px(24)

        self.phase_ready = False
        self.synced_frame_id = None
        self.synced_rd_complex = None
        self.phase_curve_raw = None
        self.phase_curve_comp = None
        self._last_known_channel_count = len(CHANNELS)
        self.channel_bias_vector = np.ones(len(CHANNELS), dtype=np.complex128)
        self.phase_calibrated = False
        self.phase_target_range_idx = None
        self.phase_target_doppler_idx = None
        self.phase_calibration_active = False
        self.phase_calibration_samples = []
        self.phase_calibration_frame_ids = []
        self.phase_calibration_range_indices = []
        self.phase_calibration_doppler_bins = []
        self.phase_calibration_target_samples = PHASE_CALIBRATION_TARGET_SAMPLES
        self.phase_calibration_last_frame_id = None
        self.phase_calibration_last_target_desc = "waiting synchronized target"
        self.phase_calibration_last_range_idx = None
        self.phase_calibration_last_doppler_bin = None
        self.phase_calibration_last_saved_path = None
        self.center_freq_hz = 2.4e9
        self.velocity_carrier_hz = None
        self.antenna_spacing_m = ANTENNA_SPACING_M
        self.range_scale_sample_rate_hz = None
        self.range_scale_source = "range bin"
        self.target_sector_min_range_bin = TARGET_SECTOR_DEFAULT_MIN_RANGE_BIN
        self.target_sector_max_range_bins = TARGET_SECTOR_DEFAULT_MAX_RANGE_BINS
        self.clicked_range_idx = None
        self.clicked_doppler_idx = None
        self.rd_doppler_min = 0.0
        self.rd_doppler_span = 1.0
        self.targets_window = QtWidgets.QWidget()
        title = "OpenISAC Top Targets"
        height = 860
        if args.sim_config:
            title += " · Bistatic" if IS_BI_MODE else " · Monostatic"
            height = 190 if IS_BI_MODE else 650
        self.targets_window.setWindowTitle(title)
        self.targets_window.resize(820, self._fit_height_to_screen(height))
        targets_layout = QtWidgets.QVBoxLayout(self.targets_window)
        self.target_sector_plot = pg.PlotWidget(title="Target Sector View")
        style_spectrum_plot(self.target_sector_plot)
        self.target_sector_plot.setLabel("left", "Forward Range (bin)")
        self.target_sector_plot.setLabel("bottom", "Cross-Range (bin)")
        self.target_sector_plot.showGrid(x=True, y=True, alpha=0.2)
        self.target_sector_plot.setAspectLocked(True)
        self.target_sector_plot.setMouseEnabled(x=False, y=False)
        self.target_sector_plot.setMenuEnabled(False)
        self.target_sector_plot.setMinimumHeight(360)
        self.target_sector_sensor_item = pg.ScatterPlotItem(
            [0.0],
            [0.0],
            symbol="t",
            size=14,
            pen=pg.mkPen(VIEWER_COLORS["text"], width=1.5),
            brush=pg.mkBrush(VIEWER_COLORS["text"]),
        )
        self.target_sector_outline_item = pg.PlotCurveItem(pen=pg.mkPen((140, 160, 180, 180), width=1.4))
        self.target_sector_base_item = pg.PlotCurveItem(pen=pg.mkPen((90, 105, 120, 150), width=1.0))
        self.target_sector_ring_items = [
            pg.PlotCurveItem(pen=pg.mkPen((90, 105, 120, 90), width=1.0))
            for _ in range(TARGET_SECTOR_RANGE_RINGS)
        ]
        self.target_sector_spoke_items = [
            pg.PlotCurveItem(pen=pg.mkPen((90, 105, 120, 110), width=1.0))
            for _ in (-60.0, -30.0, 0.0, 30.0, 60.0)
        ]
        self.target_sector_points_item = pg.ScatterPlotItem(
            [],
            [],
            size=14,
            pen=pg.mkPen(VIEWER_COLORS["window"], width=1.2),
            brush=pg.mkBrush(VIEWER_COLORS["target"]),
        )
        self.target_sector_label_items = []
        self.target_sector_plot.addItem(self.target_sector_outline_item)
        self.target_sector_plot.addItem(self.target_sector_base_item)
        for item in self.target_sector_ring_items:
            self.target_sector_plot.addItem(item)
        for item in self.target_sector_spoke_items:
            self.target_sector_plot.addItem(item)
        self.target_sector_plot.addItem(self.target_sector_points_item)
        self.target_sector_plot.addItem(self.target_sector_sensor_item)

        self.target_sector_controls = QtWidgets.QWidget()
        self.target_sector_controls.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        sector_range_layout = QtWidgets.QHBoxLayout(self.target_sector_controls)
        sector_range_layout.setContentsMargins(0, 0, 0, 0)
        sector_range_layout.addWidget(QtWidgets.QLabel("Sector Min (bin):"))
        self.txt_sector_min_bin = QtWidgets.QLineEdit(str(self.target_sector_min_range_bin))
        self.txt_sector_min_bin.setToolTip("Minimum range bin used as the origin of the target sector view.")
        sector_range_layout.addWidget(self.txt_sector_min_bin)
        sector_range_layout.addWidget(QtWidgets.QLabel("Sector Max (bin):"))
        self.txt_sector_max_bin = QtWidgets.QLineEdit(str(self.target_sector_max_range_bins))
        self.txt_sector_max_bin.setToolTip("Maximum relative range shown in the target sector view.")
        sector_range_layout.addWidget(self.txt_sector_max_bin)
        on_blur(self.txt_sector_min_bin, self.set_target_sector_range)
        on_blur(self.txt_sector_max_bin, self.set_target_sector_range)
        sector_range_layout.addStretch(1)
        self.aoa_method = QtWidgets.QComboBox()
        self.aoa_method.addItem("AoA · Auto", "auto")
        self.aoa_method.addItem("AoA · Phase", "phase")
        self.aoa_method.addItem("AoA · Spectrum peak", "spectrum")
        self.aoa_method.setToolTip(
            "Auto uses phase for 2–7 receivers and the Bartlett spatial peak for 8 or more."
        )
        targets_layout.addWidget(self.aoa_method, alignment=QtCore.Qt.AlignmentFlag.AlignLeft)
        targets_layout.addWidget(self.target_sector_controls)
        targets_layout.addWidget(self.target_sector_plot)
        self.targets_text = QtWidgets.QPlainTextEdit()
        self.targets_text.setReadOnly(True)
        self.targets_text.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        targets_layout.addWidget(self.targets_text)

        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QHBoxLayout(central_widget)

        # Plot Area
        plot_widget = QtWidgets.QWidget()
        plot_widget.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding
        )
        plot_layout = QtWidgets.QVBoxLayout(plot_widget)
        main_layout.addWidget(plot_widget, stretch=1)

        # Range-Doppler Plot
        self.physical_plot_axes = SensingPlotAxes()
        self.rd_plot = pg.PlotWidget(
            title="Range-Doppler Spectrum",
            axisItems={"left": self.physical_plot_axes.range, "bottom": self.physical_plot_axes.doppler},
        )
        style_spectrum_plot(self.rd_plot)
        # RD uses col-major mapping: x <- first index(doppler), y <- second index(range)
        self.rd_img = pg.ImageItem(axisOrder="col-major")
        self.rd_plot.addItem(self.rd_img)
        self.strongest_target_label = pg.TextItem(
            "", color="#facc15", anchor=(1, 0), fill=pg.mkBrush(7, 16, 29, 190)
        )
        target_font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        target_font.setPointSize(13)
        target_font.setBold(True)
        self.strongest_target_label.setFont(target_font)
        self.strongest_target_label.setTextWidth(self._scale_px(250))
        self.strongest_target_label.setZValue(20)
        self.rd_plot.addItem(self.strongest_target_label, ignoreBounds=True)
        self.rd_plot.getViewBox().sigRangeChanged.connect(self._position_strongest_target_label)
        self.rd_plot.getViewBox().sigResized.connect(self._position_strongest_target_label)
        self.rd_plot.setLabel("left", "Range / Relative Delay (waiting for parameters)")
        self.rd_plot.setLabel("bottom", "Doppler Frequency (Hz)")
        spectrum_cmap = sensing_colormap()
        self.rd_img.setLookupTable(spectrum_cmap.getLookupTable())
        rd_default_db_levels = get_delay_doppler_display_db_range()
        self.rd_colorbar = pg.ColorBarItem(
            values=rd_default_db_levels, colorMap=spectrum_cmap, interactive=False
        )
        self.rd_colorbar.setImageItem(self.rd_img, insert_in=self.rd_plot.plotItem)
        self.rd_img.setLevels(rd_default_db_levels)

        self.rd_click_marker = pg.ScatterPlotItem(
            [], [], symbol="x", size=12, pen=pg.mkPen(VIEWER_COLORS["text"], width=2)
        )
        self.rd_cfar_marker = pg.ScatterPlotItem(
            [],
            [],
            symbol="o",
            size=4,
            pen=pg.mkPen(185, 28, 28, 230, width=1.0),
            brush=pg.mkBrush(239, 68, 68, 220),
        )
        self.rd_plot.addItem(self.rd_cfar_marker)
        self.rd_plot.addItem(self.rd_click_marker)
        self.rd_plot.scene().sigMouseClicked.connect(self.on_rd_mouse_clicked)

        plot_layout.addWidget(self.rd_plot, stretch=2 if args.sim_config else 0)

        # Micro-Doppler Plot
        self.md_plot = pg.PlotWidget(
            title="Micro-Doppler Spectrum",
            axisItems={"left": self.physical_plot_axes.micro_doppler, "bottom": self.physical_plot_axes.time},
        )
        style_spectrum_plot(self.md_plot)
        # MD uses row-major mapping: x <- second index(time), y <- first index(doppler)
        self.md_img = pg.ImageItem(axisOrder="row-major")
        self.md_plot.addItem(self.md_img)
        self.md_plot.setLabel("left", "Doppler Frequency (Hz)")
        self.md_plot.setLabel("bottom", "Time")
        self.md_img.setLookupTable(spectrum_cmap.getLookupTable())
        md_default_db_levels = get_micro_doppler_display_db_range()
        self.md_colorbar = pg.ColorBarItem(
            values=md_default_db_levels, colorMap=spectrum_cmap, interactive=False
        )
        self.md_colorbar.setImageItem(self.md_img, insert_in=self.md_plot.plotItem)
        self.md_img.setLevels(md_default_db_levels)
        plot_layout.addWidget(self.md_plot, stretch=1 if args.sim_config else 0)

        # Phase-Channel Curve Plot
        self.phase_curve_plot = pg.PlotWidget(title="Phase-Channel Curve @ Top Target")
        style_spectrum_plot(self.phase_curve_plot)
        self.phase_curve_plot.setLabel("left", "Phase (rad, unwrapped)")
        self.phase_curve_plot.setLabel("bottom", "Channel Index")
        self.phase_curve_plot.showGrid(x=True, y=True, alpha=0.3)
        self.phase_curve_plot.setYRange(-10.0, 10.0, padding=0.0)
        self.phase_curve_plot.addLegend(offset=(8, 8))
        self.phase_curve_raw_item = self.phase_curve_plot.plot(
            [], [], pen=pg.mkPen(VIEWER_COLORS["raw"], width=2), symbol="o", symbolSize=6, name="Raw"
        )
        self.phase_curve_comp_item = self.phase_curve_plot.plot(
            [],
            [],
            pen=pg.mkPen(VIEWER_COLORS["calibrated"], width=2),
            symbol="x",
            symbolSize=7,
            name="Calibrated",
        )
        plot_layout.addWidget(self.phase_curve_plot, stretch=1 if args.sim_config else 0)

        # Control Panel (inside a scroll area for small screens)
        control_panel = QtWidgets.QWidget()
        control_panel.setFixedWidth(self._control_panel_width)
        self.control_panel = control_panel
        control_panel.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        control_layout = QtWidgets.QVBoxLayout(control_panel)
        control_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        control_scroll = QtWidgets.QScrollArea()
        self.control_scroll = control_scroll
        control_scroll.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Expanding
        )
        control_scroll.setWidgetResizable(True)
        control_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        control_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        control_scroll.setWidget(control_panel)
        main_layout.addWidget(control_scroll, stretch=0)

        self._settings = ViewerSettings(SETTINGS_KEY)
        self._md_db_key = "md" if IS_BI_MODE else "independent_md"
        if args.backend:
            saved = self._settings.get("viewer_fft", [0, 0])
            if (
                isinstance(saved, list)
                and len(saved) == 2
                and all(isinstance(n, int) and n >= 0 for n in saved)
            ):
                session.backend_grid = tuple(saved)
        elif IS_BI_MODE:
            saved = self._settings.get("md_fft_size", 256)
            if saved in (256, 512, 1024, 2048):
                session.md_fft_size = saved

        self.section_connection = CollapsibleSection("Connection")
        control_layout.addWidget(self.section_connection)
        connection = self.section_connection.content_layout()
        fields = QtWidgets.QGridLayout()
        fields.setColumnStretch(0, 1)
        fields.addWidget(QtWidgets.QLabel("Backend IP"), 0, 0)
        fields.addWidget(QtWidgets.QLabel("Main port"), 0, 1)
        self.txt_backend_host = QtWidgets.QLineEdit(HOST or "127.0.0.1")
        self.txt_backend_host.setPlaceholderText("127.0.0.1")
        self.txt_backend_host.returnPressed.connect(self.connect_backend)
        self.main_port = QtWidgets.QSpinBox()
        self.main_port.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.main_port.setRange(1, 65535)
        self.main_port.setValue(args.control_port)
        self.main_port.setToolTip("network_output.control_port")
        self.main_port.lineEdit().returnPressed.connect(self.connect_backend)
        self.btn_connect_backend = QtWidgets.QPushButton("Connect")
        self.btn_connect_backend.clicked.connect(self.connect_backend)
        fields.addWidget(self.txt_backend_host, 1, 0)
        fields.addWidget(self.main_port, 1, 1)
        fields.addWidget(self.btn_connect_backend, 1, 2)
        connection.addLayout(fields)
        self.section_diagnostics = CollapsibleSection("Diagnostics", collapsed=True)
        diagnostics = self.section_diagnostics.content_layout()
        self.lbl_ports = QtWidgets.QLabel("Waiting for backend…")
        self.lbl_ports.setWordWrap(True)
        diagnostics.addWidget(self.lbl_ports)
        self._last_ports = None

        # Status Labels
        self.lbl_display = QtWidgets.QLabel("Display: CH1")
        self.lbl_fps = QtWidgets.QLabel("FPS: 0.0")
        self.lbl_queue = QtWidgets.QLabel("Queue: 0")
        self.lbl_sender = QtWidgets.QLabel("Sender: Detecting...")
        self.lbl_status = QtWidgets.QLabel("Status: Waiting for backend stream...")
        self._last_stream_update = None
        self._connecting_since = None
        self.lbl_params = QtWidgets.QLabel("Params: waiting...")
        self.lbl_buffer = QtWidgets.QLabel("MD Buffer: 0/5000")
        self.lbl_cfar = QtWidgets.QLabel("Detector: off")
        self.lbl_phase_sync = QtWidgets.QLabel("Phase Sync: waiting synchronized aggregate frame")
        self.lbl_phase_clicked = QtWidgets.QLabel("Phase@Clicked: click RD map to query")
        self.lbl_aoa_status = QtWidgets.QLabel("AoA: waiting calibration/click")

        self._status_labels = [
            self.lbl_display,
            self.lbl_fps,
            self.lbl_queue,
            self.lbl_sender,
            self.lbl_status,
            self.lbl_params,
            self.lbl_buffer,
            self.lbl_cfar,
            self.lbl_phase_sync,
            self.lbl_phase_clicked,
            self.lbl_aoa_status,
        ]

        for lbl in self._status_labels:
            lbl.setWordWrap(False)
            lbl.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            lbl.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)
            if lbl in (self.lbl_status, self.lbl_fps):
                control_layout.addWidget(lbl)
            else:
                diagnostics.addWidget(lbl)

        fixed_font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        for lbl in self._status_labels:
            lbl.setFont(fixed_font)
            lbl.setFixedWidth(self._status_label_text_width)
            self._set_status_label_text(lbl, lbl.text())
        self.targets_text.setFont(fixed_font)
        self.targets_text.setPlainText("Top Targets: waiting detector hits")
        self._update_target_sector_background(
            max_range=float(self.target_sector_max_range_bins),
            axis_unit="bin",
            scale_text=self._format_target_sector_scale_text("range bin"),
        )

        # ── Collapsible Section: Display & View ──
        self.section_display = CollapsibleSection("Display && View", collapsed=False)
        disp = self.section_display.content_layout()

        self.display_channel_selector = QtWidgets.QWidget()
        ch_select_layout = QtWidgets.QHBoxLayout(self.display_channel_selector)
        ch_select_layout.setContentsMargins(0, 0, 0, 0)
        ch_select_layout.addWidget(QtWidgets.QLabel("Display CH:"))
        self.combo_display_channel = QtWidgets.QComboBox()
        on_blur(
            self.combo_display_channel,
            lambda: self.on_display_channel_changed(self.combo_display_channel.currentIndex()),
        )
        ch_select_layout.addWidget(self.combo_display_channel)
        control_layout.addWidget(self.display_channel_selector)
        control_layout.addWidget(self.section_diagnostics)
        self.refresh_display_button_text()

        self.velocity_carrier_controls = QtWidgets.QWidget()
        velocity_layout = QtWidgets.QHBoxLayout(self.velocity_carrier_controls)
        velocity_layout.setContentsMargins(0, 0, 0, 0)
        velocity_layout.addWidget(QtWidgets.QLabel("Velocity RF Carrier (GHz):"))
        self.txt_velocity_carrier_ghz = QtWidgets.QLineEdit()
        self.txt_velocity_carrier_ghz.setPlaceholderText("Blank: Doppler (Hz)")
        self.txt_velocity_carrier_ghz.setToolTip(
            "Actual radiated RF carrier, including any external frequency conversion. "
            "Displays v = f_D c / (2 f_c) in m/s; sign follows Doppler. "
            "This display setting does not tune the USRP. Clear to return to Hz."
        )
        velocity_layout.addWidget(self.txt_velocity_carrier_ghz)
        on_blur(self.txt_velocity_carrier_ghz, self.set_velocity_carrier)
        disp.addWidget(self.velocity_carrier_controls)
        self.lbl_velocity_carrier_error = QtWidgets.QLabel()
        self.lbl_velocity_carrier_error.setWordWrap(True)
        disp.addWidget(self.lbl_velocity_carrier_error)
        self.velocity_carrier_controls.setVisible(not IS_BI_MODE)
        self.lbl_velocity_carrier_error.setVisible(not IS_BI_MODE)

        self.section_dd = CollapsibleSection("Delay-Doppler (DD)", collapsed=False)
        dd = self.section_dd.content_layout()
        self.section_md = CollapsibleSection("Micro-Doppler", collapsed=False)
        md = self.section_md.content_layout()

        if IS_BI_MODE:
            # Range Bin
            rb_layout = QtWidgets.QHBoxLayout()
            rb_layout.addWidget(QtWidgets.QLabel("UE MD Range Bin:" if args.backend else "Range Bin:"))
            self.txt_range_bin = QtWidgets.QLineEdit(str(selected_range_bin))
            on_blur(self.txt_range_bin, self.set_range_bin)
            rb_layout.addWidget(self.txt_range_bin)
            md.addLayout(rb_layout)

        fft_layout = QtWidgets.QHBoxLayout()
        fft_layout.addWidget(QtWidgets.QLabel("Delay FFT:"))
        self.txt_delay_fft = QtWidgets.QLineEdit(str(get_processing_range_fft_size()))
        on_blur(self.txt_delay_fft, self.set_delay_fft_size)
        fft_layout.addWidget(self.txt_delay_fft)
        dd.addLayout(fft_layout)
        if args.backend:
            presets = QtWidgets.QHBoxLayout()
            presets.addWidget(QtWidgets.QLabel("Delay zero-padding"))
            for factor in (1, 2, 4, 8, 16):
                button = QtWidgets.QPushButton(f"{factor}×")
                button.clicked.connect(lambda _, multiplier=factor: self.set_delay_padding(multiplier))
                presets.addWidget(button)
            dd.addLayout(presets)

        doppler_fft_layout = QtWidgets.QHBoxLayout()
        doppler_fft_layout.addWidget(QtWidgets.QLabel("Doppler FFT:"))
        self.txt_doppler_fft = QtWidgets.QLineEdit(str(get_processing_doppler_fft_size()))
        on_blur(self.txt_doppler_fft, self.set_doppler_fft_size)
        doppler_fft_layout.addWidget(self.txt_doppler_fft)
        dd.addLayout(doppler_fft_layout)

        delay_view_layout = QtWidgets.QHBoxLayout()
        delay_view_layout.addWidget(QtWidgets.QLabel("Delay View:"))
        self.txt_delay_view = QtWidgets.QLineEdit(str(get_display_range_bin_limit()))
        on_blur(self.txt_delay_view, self.set_delay_view_bins)
        delay_view_layout.addWidget(self.txt_delay_view)
        dd.addLayout(delay_view_layout)

        doppler_view_layout = QtWidgets.QHBoxLayout()
        doppler_view_layout.addWidget(QtWidgets.QLabel("Doppler View:"))
        self.txt_doppler_view = QtWidgets.QLineEdit(str(get_display_doppler_bin_limit()))
        on_blur(self.txt_doppler_view, self.set_doppler_view_bins)
        doppler_view_layout.addWidget(self.txt_doppler_view)
        dd.addLayout(doppler_view_layout)

        delay_doppler_db_layout = QtWidgets.QHBoxLayout()
        delay_doppler_db_layout.addWidget(QtWidgets.QLabel("Delay Doppler dB:"))
        self.txt_delay_doppler_db_min = QtWidgets.QLineEdit(f"{DISPLAY_RD_DB_MIN:.1f}")
        self.txt_delay_doppler_db_min.setPlaceholderText("Min")
        self.txt_delay_doppler_db_max = QtWidgets.QLineEdit(f"{DISPLAY_RD_DB_MAX:.1f}")
        self.txt_delay_doppler_db_max.setPlaceholderText("Max")
        on_blur(self.txt_delay_doppler_db_min, self.apply_delay_doppler_display_db_range)
        on_blur(self.txt_delay_doppler_db_max, self.apply_delay_doppler_display_db_range)
        delay_doppler_db_layout.addWidget(self.txt_delay_doppler_db_min)
        delay_doppler_db_layout.addWidget(self.txt_delay_doppler_db_max)
        dd.addLayout(delay_doppler_db_layout)

        micro_doppler_db_layout = QtWidgets.QHBoxLayout()
        micro_doppler_db_layout.addWidget(QtWidgets.QLabel("MicroDoppler dB:"))
        self.txt_micro_doppler_db_min = QtWidgets.QLineEdit(f"{DISPLAY_MD_DB_MIN:.1f}")
        self.txt_micro_doppler_db_min.setPlaceholderText("Min")
        self.txt_micro_doppler_db_max = QtWidgets.QLineEdit(f"{DISPLAY_MD_DB_MAX:.1f}")
        self.txt_micro_doppler_db_max.setPlaceholderText("Max")
        on_blur(self.txt_micro_doppler_db_min, self.apply_micro_doppler_display_db_range)
        on_blur(self.txt_micro_doppler_db_max, self.apply_micro_doppler_display_db_range)
        micro_doppler_db_layout.addWidget(self.txt_micro_doppler_db_min)
        micro_doppler_db_layout.addWidget(self.txt_micro_doppler_db_max)
        md.addLayout(micro_doppler_db_layout)

        if IS_BI_MODE:
            md_fft_row = QtWidgets.QHBoxLayout()
            md_fft_row.addWidget(QtWidgets.QLabel("STFT FFT points:"))
            self.md_fft = QtWidgets.QComboBox()
            self.md_fft.addItems(["256", "512", "1024", "2048"])
            self.md_fft.setCurrentText(str(session.md_fft_size))
            md_fft_row.addWidget(self.md_fft)
            on_blur(self.md_fft, self.set_md_fft_size)
            md.addLayout(md_fft_row)
            self.md_fft_status = QtWidgets.QLabel("Main spectrum · 256-sample window · 64-sample hop")
            md.addWidget(self.md_fft_status)
        self._fit_pending = set()
        for key, layout, title, low, high in (
            ("rd", dd, "Fit DD levels", args.delay_doppler_db_min, args.delay_doppler_db_max),
            ("md", md, "Fit micro-Doppler levels", args.micro_doppler_db_min, args.micro_doppler_db_max),
        ):
            if not args.backend and (key == "rd" or IS_BI_MODE):
                continue
            prefix = "rd" if key == "rd" else self._md_db_key
            if (
                args.display_db_min == DEFAULT_DISPLAY_DB_MIN
                and args.display_db_max == DEFAULT_DISPLAY_DB_MAX
                and low is None
                and high is None
                and self._settings.get(prefix + "_db_min") is None
                and self._settings.get(prefix + "_db_max") is None
            ):
                self._fit_pending.add(key)
            button = QtWidgets.QPushButton(title)
            button.clicked.connect(lambda _, target=key: self.fit_spectrum_levels(target=target))
            layout.addWidget(button)
        if args.backend:
            self.dd_fft_status = QtWidgets.QLabel(f"Viewer FFT · 0 uses native {BACKEND_ROLE} points")
            self.dd_fft_status.setWordWrap(True)
            dd.addWidget(self.dd_fft_status)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("Refresh limit"))
            self.refresh_limit = QtWidgets.QSpinBox()
            self.refresh_limit.setRange(1, 100)
            self.refresh_limit.setSuffix(" fps")
            self.refresh_limit.setValue(int(self._settings.get("refresh_limit", 50)))
            on_blur(self.refresh_limit, lambda: self.set_refresh_limit(self.refresh_limit.value()))
            row.addWidget(self.refresh_limit)
            disp.addLayout(row)
        control_layout.addWidget(self.section_display)
        control_layout.addWidget(self.section_dd)
        control_layout.addWidget(self.section_md)
        self.sections = {
            "connection": self.section_connection,
            "diagnostics": self.section_diagnostics,
            "display": self.section_display,
            "dd": self.section_dd,
            "md": self.section_md,
        }
        if not IS_BI_MODE:
            from sensing_viewer.dd_panel import MicroDopplerControls

            self.md_controls = MicroDopplerControls(
                self.md_plot, self.md_img, self.physical_plot_axes, HOST, display_channel
            )
            md.addWidget(self.md_controls)
            panel = self.md_controls.panel
            control_layout.insertWidget(
                control_layout.indexOf(self.section_diagnostics), panel.recorder.recording_indicator
            )
            panel.recorder.set_channel_count(len(CHANNELS))
            control_layout.addWidget(panel.recorder)
            self.sections.update(iq=panel.recorder, iq_group=panel.recorder.group_section)
            self.md_controls.picture_changed.connect(self._capture_updated)
            self.md_controls.span.setValue(float(self._settings.get("md_span_hz", 0)))
            self.md_controls.span_committed.connect(lambda value: self._settings.set("md_span_hz", value))

        # ── Collapsible Section: Delay Estimation ──
        self.section_superres = CollapsibleSection("Delay Estimation", collapsed=True)
        superres_sec = self.section_superres.content_layout()

        self.superres_controls = QtWidgets.QWidget()
        superres_layout = QtWidgets.QVBoxLayout(self.superres_controls)
        superres_layout.setContentsMargins(0, 0, 0, 0)
        superres_layout.setSpacing(6)

        superres_mode_layout = QtWidgets.QHBoxLayout()
        superres_mode_layout.addWidget(QtWidgets.QLabel("Delay Estimator:"))
        self.combo_delay_estimator = QtWidgets.QComboBox()
        self.combo_delay_estimator.addItem("FFT", DELAY_ESTIMATOR_FFT)
        self.combo_delay_estimator.addItem("MUSIC", DELAY_ESTIMATOR_MUSIC)
        self.combo_delay_estimator.addItem("CAPON", DELAY_ESTIMATOR_CAPON)
        self.combo_delay_estimator.addItem("ROOTMUSIC", DELAY_ESTIMATOR_ROOTMUSIC)
        self.combo_delay_estimator.addItem("ESPRIT", DELAY_ESTIMATOR_ESPRIT)
        on_blur(
            self.combo_delay_estimator,
            lambda: self.on_delay_estimator_changed(self.combo_delay_estimator.currentIndex()),
        )
        superres_mode_layout.addWidget(self.combo_delay_estimator)
        superres_layout.addLayout(superres_mode_layout)

        superres_threshold_layout = QtWidgets.QHBoxLayout()
        superres_threshold_layout.addWidget(QtWidgets.QLabel("Peak Rel(dB):"))
        self.txt_superres_peak_rel = QtWidgets.QLineEdit(f"{superres_peak_rel_threshold_db:.1f}")
        on_blur(self.txt_superres_peak_rel, self.apply_superres_settings)
        superres_threshold_layout.addWidget(self.txt_superres_peak_rel)
        superres_layout.addLayout(superres_threshold_layout)
        superres_sec.addWidget(self.superres_controls)
        control_layout.addWidget(self.section_superres)

        # ── Collapsible Section: Target Detection ──
        self.section_detection = CollapsibleSection("Target Detection", collapsed=True)
        det_sec = self.section_detection.content_layout()

        self.local_detector_selector = QtWidgets.QWidget()
        local_detector_select_layout = QtWidgets.QHBoxLayout(self.local_detector_selector)
        local_detector_select_layout.setContentsMargins(0, 0, 0, 0)
        local_detector_select_layout.addWidget(QtWidgets.QLabel("Local Detector:"))
        self.combo_local_detector = QtWidgets.QComboBox()
        self.combo_local_detector.addItem("OS-CFAR", LOCAL_DETECTOR_OS_CFAR)
        self.combo_local_detector.addItem("CLEAN", LOCAL_DETECTOR_CLEAN)
        on_blur(
            self.combo_local_detector,
            lambda: self.on_local_detector_changed(self.combo_local_detector.currentIndex()),
        )
        local_detector_select_layout.addWidget(self.combo_local_detector)
        det_sec.addWidget(self.local_detector_selector)

        self.btn_cfar = QtWidgets.QPushButton("Local OS-CFAR: OFF")
        self.btn_cfar.setCheckable(True)
        self.btn_cfar.setChecked(False)
        self.btn_cfar.clicked.connect(self.toggle_cfar)
        det_sec.addWidget(self.btn_cfar)
        if args.backend:
            self.overlay_mode = QtWidgets.QComboBox()
            self.overlay_mode.addItems(["Target peaks", "All CFAR hits", "No markers"])
            self.overlay_mode.setCurrentIndex(int(self._settings.get("overlay_mode", 0)))
            self._overlay_index = self.overlay_mode.currentIndex()
            on_blur(self.overlay_mode, lambda: self.change_backend_overlay(self.overlay_mode.currentIndex()))
            det_sec.addWidget(self.overlay_mode)

        self.fit_peak = QtWidgets.QPushButton("Peak interpolation", checkable=True)
        self.fit_peak.setToolTip(
            "Refine range and Doppler for FFT peaks detected by OS-CFAR. "
            "In Spectrum peak mode, also refine the angle estimate."
        )
        det_sec.addWidget(self.fit_peak)

        self.local_detector_controls = QtWidgets.QWidget()
        local_detector_layout = QtWidgets.QVBoxLayout(self.local_detector_controls)
        local_detector_layout.setContentsMargins(0, 0, 0, 0)
        local_detector_layout.setSpacing(6)

        self.local_os_cfar_controls = QtWidgets.QWidget()
        local_os_cfar_layout = QtWidgets.QVBoxLayout(self.local_os_cfar_controls)
        local_os_cfar_layout.setContentsMargins(0, 0, 0, 0)
        local_os_cfar_layout.setSpacing(6)

        local_os_rank_layout = QtWidgets.QHBoxLayout()
        local_os_rank_layout.addWidget(QtWidgets.QLabel("Rank(%):"))
        self.txt_local_cfar_rank = QtWidgets.QLineEdit(f"{cfar_os_rank_percent:.0f}")
        local_os_rank_layout.addWidget(self.txt_local_cfar_rank)
        local_os_cfar_layout.addLayout(local_os_rank_layout)

        local_os_train_layout = QtWidgets.QHBoxLayout()
        local_os_train_layout.addWidget(QtWidgets.QLabel("Train D:"))
        self.txt_local_cfar_train_d = QtWidgets.QLineEdit(str(cfar_train_doppler))
        local_os_train_layout.addWidget(self.txt_local_cfar_train_d)
        local_os_train_layout.addWidget(QtWidgets.QLabel("Train R:"))
        self.txt_local_cfar_train_r = QtWidgets.QLineEdit(str(cfar_train_range))
        local_os_train_layout.addWidget(self.txt_local_cfar_train_r)
        local_os_cfar_layout.addLayout(local_os_train_layout)

        local_os_guard_layout = QtWidgets.QHBoxLayout()
        local_os_guard_layout.addWidget(QtWidgets.QLabel("Guard D:"))
        self.txt_local_cfar_guard_d = QtWidgets.QLineEdit(str(cfar_guard_doppler))
        local_os_guard_layout.addWidget(self.txt_local_cfar_guard_d)
        local_os_guard_layout.addWidget(QtWidgets.QLabel("Guard R:"))
        self.txt_local_cfar_guard_r = QtWidgets.QLineEdit(str(cfar_guard_range))
        local_os_guard_layout.addWidget(self.txt_local_cfar_guard_r)
        local_os_cfar_layout.addLayout(local_os_guard_layout)

        local_os_suppress_layout = QtWidgets.QHBoxLayout()
        local_os_suppress_layout.addWidget(QtWidgets.QLabel("Supp D:"))
        self.txt_local_cfar_suppress_d = QtWidgets.QLineEdit(str(cfar_os_suppress_doppler))
        local_os_suppress_layout.addWidget(self.txt_local_cfar_suppress_d)
        local_os_suppress_layout.addWidget(QtWidgets.QLabel("Supp R:"))
        self.txt_local_cfar_suppress_r = QtWidgets.QLineEdit(str(cfar_os_suppress_range))
        local_os_suppress_layout.addWidget(self.txt_local_cfar_suppress_r)
        local_os_cfar_layout.addLayout(local_os_suppress_layout)

        local_os_misc_layout = QtWidgets.QHBoxLayout()
        local_os_misc_layout.addWidget(QtWidgets.QLabel("Alpha(dB):"))
        self.txt_local_cfar_alpha = QtWidgets.QLineEdit(f"{cfar_alpha_db:.2f}")
        local_os_misc_layout.addWidget(self.txt_local_cfar_alpha)
        local_os_misc_layout.addWidget(QtWidgets.QLabel("Min R:"))
        self.txt_local_cfar_min_range = QtWidgets.QLineEdit(str(cfar_min_range_bin))
        local_os_misc_layout.addWidget(self.txt_local_cfar_min_range)
        local_os_misc_layout.addWidget(QtWidgets.QLabel("Min P(dB):"))
        self.txt_local_cfar_min_power = QtWidgets.QLineEdit(f"{cfar_min_power_db:.1f}")
        local_os_misc_layout.addWidget(self.txt_local_cfar_min_power)
        local_os_cfar_layout.addLayout(local_os_misc_layout)

        local_os_dc_layout = QtWidgets.QHBoxLayout()
        local_os_dc_layout.addWidget(QtWidgets.QLabel("DC Excl:"))
        self.txt_local_cfar_dc_excl = QtWidgets.QLineEdit(str(cfar_dc_exclusion_bins))
        if args.backend:
            self.backend_feedback = QtWidgets.QLabel(
                f"Changes are sent to the {BACKEND_ROLE} when you leave a field."
            )
            self.backend_feedback.setWordWrap(True)
            local_os_cfar_layout.addWidget(self.backend_feedback)
        local_os_dc_layout.addWidget(self.txt_local_cfar_dc_excl)
        local_os_cfar_layout.addLayout(local_os_dc_layout)
        for field in self.local_os_cfar_controls.findChildren(QtWidgets.QLineEdit):
            on_blur(field, self.apply_backend_cfar if args.backend else self.apply_local_cfar_settings)
        local_detector_layout.addWidget(self.local_os_cfar_controls)

        self.local_clean_controls = QtWidgets.QWidget()
        local_clean_layout = QtWidgets.QVBoxLayout(self.local_clean_controls)
        local_clean_layout.setContentsMargins(0, 0, 0, 0)
        local_clean_layout.setSpacing(6)

        clean_main_layout = QtWidgets.QHBoxLayout()
        clean_main_layout.addWidget(QtWidgets.QLabel("Loop Gain:"))
        self.txt_clean_loop_gain = QtWidgets.QLineEdit(f"{clean_loop_gain:.2f}")
        clean_main_layout.addWidget(self.txt_clean_loop_gain)
        clean_main_layout.addWidget(QtWidgets.QLabel("Max Targets:"))
        self.txt_clean_max_targets = QtWidgets.QLineEdit(str(clean_max_targets))
        clean_main_layout.addWidget(self.txt_clean_max_targets)
        local_clean_layout.addLayout(clean_main_layout)

        clean_misc_layout = QtWidgets.QHBoxLayout()
        clean_misc_layout.addWidget(QtWidgets.QLabel("Min R:"))
        self.txt_clean_min_range = QtWidgets.QLineEdit(str(cfar_min_range_bin))
        clean_misc_layout.addWidget(self.txt_clean_min_range)
        clean_misc_layout.addWidget(QtWidgets.QLabel("Min P(dB):"))
        self.txt_clean_min_power = QtWidgets.QLineEdit(f"{clean_min_power_db:.1f}")
        clean_misc_layout.addWidget(self.txt_clean_min_power)
        local_clean_layout.addLayout(clean_misc_layout)

        clean_dc_layout = QtWidgets.QHBoxLayout()
        clean_dc_layout.addWidget(QtWidgets.QLabel("DC Excl:"))
        self.txt_clean_dc_excl = QtWidgets.QLineEdit(str(cfar_dc_exclusion_bins))
        on_blur(self.txt_clean_loop_gain, self.apply_clean_settings)
        on_blur(self.txt_clean_max_targets, self.apply_clean_settings)
        on_blur(self.txt_clean_min_range, self.apply_clean_settings)
        on_blur(self.txt_clean_min_power, self.apply_clean_settings)
        on_blur(self.txt_clean_dc_excl, self.apply_clean_settings)
        clean_dc_layout.addWidget(self.txt_clean_dc_excl)
        local_clean_layout.addLayout(clean_dc_layout)
        local_detector_layout.addWidget(self.local_clean_controls)
        det_sec.addWidget(self.local_detector_controls)
        control_layout.addWidget(self.section_detection)

        # ── Collapsible Section: Clustering ──
        self.section_cluster = CollapsibleSection("Clustering", collapsed=True)
        clust_sec = self.section_cluster.content_layout()

        self.cluster_controls = QtWidgets.QWidget()
        cluster_gap_layout = QtWidgets.QHBoxLayout(self.cluster_controls)
        cluster_gap_layout.setContentsMargins(0, 0, 0, 0)
        cluster_gap_layout.addWidget(QtWidgets.QLabel("DBSCAN Eps:"))
        self.lbl_dbscan_eps = QtWidgets.QLabel("")
        cluster_gap_layout.addWidget(self.lbl_dbscan_eps)
        cluster_gap_layout.addWidget(QtWidgets.QLabel("MinPts:"))
        self.txt_cluster_min_samples = QtWidgets.QLineEdit(str(target_dbscan_min_samples))
        cluster_gap_layout.addWidget(self.txt_cluster_min_samples)
        on_blur(self.txt_cluster_min_samples, self.apply_target_cluster_settings)
        clust_sec.addWidget(self.cluster_controls)
        control_layout.addWidget(self.section_cluster)

        # ── Collapsible Section: Alignment ──
        self.section_align = CollapsibleSection("Alignment", collapsed=True)
        align_sec = self.section_align.content_layout()

        align_layout = QtWidgets.QHBoxLayout()
        align_layout.addWidget(QtWidgets.QLabel("Delay:"))
        self.txt_delay = QtWidgets.QLineEdit("0")
        on_blur(self.txt_delay, self.apply_alignment)
        align_layout.addWidget(self.txt_delay)
        align_sec.addLayout(align_layout)

        quick_layout = QtWidgets.QHBoxLayout()
        for label, val in [
            ("+57600", 57600),
            ("-57600", -57600),
            ("+10", 10),
            ("-10", -10),
            ("+1", 1),
            ("-1", -1),
        ]:
            btn = QtWidgets.QPushButton(label)
            btn.clicked.connect(lambda ch, v=val: send_alignment_command(v))
            quick_layout.addWidget(btn)
        align_sec.addLayout(quick_layout)
        control_layout.addWidget(self.section_align)

        # ── Collapsible Section: Hardware & RF ──
        self.section_hw = CollapsibleSection("Hardware && RF", collapsed=True)
        hw_sec = self.section_hw.content_layout()
        strd_layout = QtWidgets.QHBoxLayout()
        strd_layout.addWidget(QtWidgets.QLabel("STRD:"))
        self.txt_strd = QtWidgets.QLineEdit("20")
        on_blur(self.txt_strd, self.set_strd)
        strd_layout.addWidget(self.txt_strd)
        dd.addLayout(strd_layout)

        decimation_layout = QtWidgets.QHBoxLayout()
        decimation_layout.addWidget(QtWidgets.QLabel("Frame every N:"))
        self.spin_frame_decimation = QtWidgets.QSpinBox()
        self.spin_frame_decimation.setRange(1, 1000)
        self.spin_frame_decimation.setValue(1)
        self.spin_frame_decimation.setToolTip(
            "Process/output one complete sensing frame out of N. "
            "1 keeps all frames; STRD and within-frame Doppler sampling stay unchanged."
        )
        decimation_layout.addWidget(self.spin_frame_decimation)
        on_blur(self.spin_frame_decimation, self.set_frame_decimation)
        dd.addLayout(decimation_layout)

        self.tx_gain_controls = QtWidgets.QWidget()
        tx_gain_layout = QtWidgets.QHBoxLayout(self.tx_gain_controls)
        tx_gain_layout.setContentsMargins(0, 0, 0, 0)
        tx_gain_layout.addWidget(QtWidgets.QLabel("TX Gain(dB):"))
        self.txt_tx_gain = QtWidgets.QLineEdit("20.0")
        on_blur(self.txt_tx_gain, self.set_tx_gain)
        tx_gain_layout.addWidget(self.txt_tx_gain)
        hw_sec.addWidget(self.tx_gain_controls)

        self.rx_gain_controls = QtWidgets.QWidget()
        rx_gain_layout = QtWidgets.QHBoxLayout(self.rx_gain_controls)
        rx_gain_layout.setContentsMargins(0, 0, 0, 0)
        rx_gain_layout.addWidget(QtWidgets.QLabel("RX Gain(dB):"))
        self.txt_rx_gain = QtWidgets.QLineEdit("30.0")
        on_blur(self.txt_rx_gain, self.set_rx_gain)
        rx_gain_layout.addWidget(self.txt_rx_gain)
        hw_sec.addWidget(self.rx_gain_controls)

        btn_hsys_cal = QtWidgets.QPushButton("Calibrate Hsys")
        btn_hsys_cal.clicked.connect(send_system_response_calibration_command)
        hw_sec.addWidget(btn_hsys_cal)

        self.aoa_freq_controls = QtWidgets.QWidget()
        aoa_freq_layout = QtWidgets.QHBoxLayout(self.aoa_freq_controls)
        aoa_freq_layout.setContentsMargins(0, 0, 0, 0)
        aoa_freq_layout.addWidget(QtWidgets.QLabel("Center Freq(GHz):"))
        self.txt_center_freq_ghz = QtWidgets.QLineEdit("2.4")
        on_blur(self.txt_center_freq_ghz, self.set_center_freq)
        aoa_freq_layout.addWidget(self.txt_center_freq_ghz)
        hw_sec.addWidget(self.aoa_freq_controls)

        self.aoa_spacing_controls = QtWidgets.QWidget()
        aoa_spacing_layout = QtWidgets.QHBoxLayout(self.aoa_spacing_controls)
        aoa_spacing_layout.setContentsMargins(0, 0, 0, 0)
        aoa_spacing_layout.addWidget(QtWidgets.QLabel("Ant Spacing(mm):"))
        self.txt_antenna_spacing_mm = QtWidgets.QLineEdit(f"{self.antenna_spacing_m * 1e3:.3f}")
        on_blur(self.txt_antenna_spacing_mm, self.set_antenna_spacing)
        aoa_spacing_layout.addWidget(self.txt_antenna_spacing_mm)
        hw_sec.addWidget(self.aoa_spacing_controls)

        self.btn_calibrate = QtWidgets.QPushButton("Calibrate Phase")
        self.btn_calibrate.clicked.connect(self.calibrate_phase_bias)
        hw_sec.addWidget(self.btn_calibrate)
        self._refresh_phase_calibration_button()
        control_layout.addWidget(self.section_hw)

        # Micro-Doppler Toggle
        if IS_BI_MODE:
            self.btn_md = QtWidgets.QPushButton("Micro-Doppler: ON")
            self.btn_md.setCheckable(True)
            self.btn_md.setChecked(True)
            self.btn_md.clicked.connect(self.toggle_micro_doppler)
            md.insertWidget(0, self.btn_md)
        self.btn_mti = QtWidgets.QPushButton("MTI")
        self.update_toggle_style(self.btn_mti, enable_mti)
        self.btn_mti.clicked.connect(self.toggle_mti)
        dd.addWidget(self.btn_mti)
        self.rd_cutoff = QtWidgets.QDoubleSpinBox()
        self.rd_cutoff.setDecimals(1)
        self.rd_cutoff.setRange(0, 52428.5)
        self.rd_cutoff.setSpecialValueText("Auto")
        self.rd_cutoff.setToolTip(
            "One-sided −3 dB cutoff in Hz. Set 0 for the original fixed filter. "
            "MTI must be on to suppress clutter."
        )
        self.rd_cutoff.setEnabled(False)
        on_blur(self.rd_cutoff, self.set_rd_cutoff)
        cutoff_row = QtWidgets.QFormLayout()
        cutoff_row.addRow("MTI Cutoff (Hz)", self.rd_cutoff)
        dd.addLayout(cutoff_row)

        self.btn_range_win = QtWidgets.QPushButton("Range Window")
        self.update_toggle_style(self.btn_range_win, enable_range_window)
        self.btn_range_win.clicked.connect(self.toggle_range_win)
        self.range_window_combo = self._add_window_selector(dd, self.btn_range_win)

        self.btn_doppler_win = QtWidgets.QPushButton("Doppler Window")
        self.update_toggle_style(self.btn_doppler_win, enable_doppler_window)
        self.btn_doppler_win.clicked.connect(self.toggle_doppler_win)
        self.doppler_window_combo = self._add_window_selector(dd, self.btn_doppler_win)

        # Save
        save_layout = QtWidgets.QHBoxLayout()
        for name, fn in [("Save Raw", self.save_raw), ("Save RD", self.save_rd), ("Save MD", self.save_md)]:
            btn = QtWidgets.QPushButton(name)
            btn.clicked.connect(fn)
            save_layout.addWidget(btn)
        disp.addLayout(save_layout)
        control_layout.addStretch()
        self.sections.update(
            superres=self.section_superres,
            detection=self.section_detection,
            cluster=self.section_cluster,
            align=self.section_align,
            hw=self.section_hw,
        )

        # ── Load saved settings, then connect persistence ──
        self._load_and_apply_settings()
        if args.display_range_bins is not None:
            self.txt_delay_view.setText(str(args.display_range_bins))
            self.set_delay_view_bins()
        if args.display_doppler_bins is not None:
            self.txt_doppler_view.setText(str(args.display_doppler_bins))
            self.set_doppler_view_bins()
        if args.backend:
            self.txt_tx_gain.setToolTip("Requested TX gain in dB. Leave the field to send.")
            self.txt_rx_gain.setToolTip(
                "Requested RX gain in dB. Leave the field to send for the displayed channel."
            )
            for field, points in zip((self.txt_delay_fft, self.txt_doppler_fft), session.backend_grid):
                field.setText(str(points))
                field.setToolTip(
                    f"Viewer zero-padding of the complex {BACKEND_ROLE} grid. Use 0 for native points."
                )
            self.section_cluster.hide()

            if IS_BI_MODE:
                self.btn_md.clicked.connect(
                    lambda checked: send_shared_control_command(b"MDEN", int(checked))
                )
            self.btn_cfar.clicked.connect(lambda checked: send_shared_control_command(b"CFEN", int(checked)))
            self._last_backend_params = None
            self.btn_cfar.setToolTip(f"Enable OS-CFAR at the {BACKEND_ROLE} for all sensing channels.")
        self._connect_settings_persistence()
        self._parameter_wheel = ParameterWheel(control_scroll)
        self._set_spectrum_titles()

        if self.md_controls:
            self.md_controls.follow(HOST, display_channel, session.ports, reconnect=True)
        self._auto_load_latest_phase_calibration()

        # Timer
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_plots)
        # Keep the high polling cadence, but skip the body when no new frame arrived.
        self.timer.start(DISPLAY_TIMER_INTERVAL_MS)
        if args.backend:
            self.set_refresh_limit(self.refresh_limit.value())

        self.last_update_time = time.time()
        self.frame_count = 0
        self.total_dsp_time = 0.0
        self._last_rendered_display_key = None
        self._last_top_targets_key = None
        self._force_ui_refresh = True
        self.targets_window.show()

        self.combo_delay_estimator.blockSignals(True)
        self.combo_delay_estimator.setCurrentIndex(self.combo_delay_estimator.findData(delay_estimator_mode))
        self.combo_delay_estimator.blockSignals(False)
        self.combo_local_detector.blockSignals(True)
        self.combo_local_detector.setCurrentIndex(self.combo_local_detector.findData(local_detector_mode))
        self.combo_local_detector.blockSignals(False)
        self.local_detector_controls.setVisible(True)
        self.local_os_cfar_controls.setVisible(local_detector_mode == LOCAL_DETECTOR_OS_CFAR)
        self.local_clean_controls.setVisible(local_detector_mode == LOCAL_DETECTOR_CLEAN)
        self.refresh_detector_controls(force=True)
        self._apply_mode_visibility()
        self._apply_control_panel_width()

    def _fit_height_to_screen(self, desired_height):
        screen = QtGui.QGuiApplication.primaryScreen()
        if screen is None:
            return int(desired_height)
        available_height = int(screen.availableGeometry().height())
        # QWidget heights do not fully account for the native title bar/frame before show().
        # Leave headroom for the initial size only; users can still maximize or drag taller.
        frame_headroom = 48
        return max(320, min(int(desired_height), available_height - frame_headroom))

    def _scale_px(self, value):
        # Qt widget sizes are already expressed in logical pixels under high-DPI scaling.
        # Keep the right control panel wide enough instead of shrinking it by DPI.
        return max(1, int(round(float(value))))

    def _angle_ui_available(self):
        return bool(VIEWER_CONFIG.supports_phase_calibration and len(CHANNELS) >= 2)

    def _apply_mode_visibility(self):
        angle_ui = self._angle_ui_available()
        multi_channel = len(CHANNELS) > 1

        for attr, visible in (
            ("display_channel_selector", multi_channel),
            ("phase_curve_plot", angle_ui),
            ("lbl_phase_sync", angle_ui),
            ("lbl_phase_clicked", angle_ui),
            ("lbl_aoa_status", angle_ui),
            ("aoa_method", angle_ui),
            ("target_sector_controls", angle_ui),
            ("target_sector_plot", angle_ui),
            ("section_superres", VIEWER_CONFIG.supports_superresolution and not args.backend),
            ("tx_gain_controls", VIEWER_CONFIG.supports_gain_control),
            ("rx_gain_controls", VIEWER_CONFIG.supports_gain_control),
            ("aoa_freq_controls", angle_ui),
            ("aoa_spacing_controls", angle_ui),
            ("btn_calibrate", angle_ui),
        ):
            if hasattr(self, attr):
                getattr(self, attr).setVisible(bool(visible))

        if not VIEWER_CONFIG.supports_os_cfar:
            for attr, visible in (
                ("local_detector_selector", False),
                ("local_os_cfar_controls", False),
                ("local_clean_controls", True),
            ):
                if hasattr(self, attr):
                    getattr(self, attr).setVisible(bool(visible))

    # ── Settings Persistence ──────────────────────────────────────────

    def _estimator_changed(self, *_):
        self._aoa_method = self.aoa_method.currentData()
        self._settings.set("aoa_method", self._aoa_method)
        self._settings.set("peak_interpolation", self.fit_peak.isChecked())
        self._last_top_targets_key = None
        self._force_ui_refresh = True

    def _load_and_apply_settings(self):
        """Load saved viewer settings and apply them to UI widgets."""
        global show_micro_doppler, cfar_enabled
        global enable_mti, enable_range_window, enable_doppler_window
        global range_window_kind, doppler_window_kind
        global delay_estimator_mode, local_detector_mode
        s = self._settings
        if sim_settings:
            # Keep display preferences between runs with the same OFDM grid.
            fft_keys = ("delay_fft", "doppler_fft")
            grid = [sim_settings[k] for k in fft_keys]
            grid_changed = s.get("sim_fft_grid") != grid
            for key, value in sim_settings.items():
                if key == "strd" or s.get(key) is None or (grid_changed and key in fft_keys):
                    s.set(key, value)
            s.set("sim_fft_grid", grid)
        self.fit_peak.setChecked(bool(s.get("peak_interpolation", True)))
        self.fit_peak.toggled.connect(self._estimator_changed)
        self.aoa_method.setCurrentIndex(max(0, self.aoa_method.findData(s.get("aoa_method", "auto"))))
        self._aoa_method = self.aoa_method.currentData()
        on_blur(self.aoa_method, self._estimator_changed)

        def _restore_text(key, widget):
            value = s.get(key)
            if value is not None:
                widget.setText(str(value))

        def _restore_combo(key, combo):
            value = s.get(key)
            if value is None:
                return
            idx = combo.findData(value)
            if idx >= 0:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)

        # Display
        for key, widget in [
            ("delay_fft", self.txt_delay_fft),
            ("doppler_fft", self.txt_doppler_fft),
            ("delay_view", self.txt_delay_view),
            ("doppler_view", self.txt_doppler_view),
            ("rd_db_min", self.txt_delay_doppler_db_min),
            ("rd_db_max", self.txt_delay_doppler_db_max),
            (self._md_db_key + "_db_min", self.txt_micro_doppler_db_min),
            (self._md_db_key + "_db_max", self.txt_micro_doppler_db_max),
            ("superres_peak_rel", self.txt_superres_peak_rel),
            ("cfar_rank", self.txt_local_cfar_rank),
            ("cfar_train_d", self.txt_local_cfar_train_d),
            ("cfar_train_r", self.txt_local_cfar_train_r),
            ("cfar_guard_d", self.txt_local_cfar_guard_d),
            ("cfar_guard_r", self.txt_local_cfar_guard_r),
            ("cfar_suppress_d", self.txt_local_cfar_suppress_d),
            ("cfar_suppress_r", self.txt_local_cfar_suppress_r),
            ("cfar_alpha", self.txt_local_cfar_alpha),
            ("cfar_min_range", self.txt_local_cfar_min_range),
            ("cfar_min_power", self.txt_local_cfar_min_power),
            ("cfar_dc_excl", self.txt_local_cfar_dc_excl),
            ("clean_loop_gain", self.txt_clean_loop_gain),
            ("clean_max_targets", self.txt_clean_max_targets),
            ("clean_min_range", self.txt_clean_min_range),
            ("clean_min_power", self.txt_clean_min_power),
            ("clean_dc_excl", self.txt_clean_dc_excl),
            ("dbscan_min_samples", self.txt_cluster_min_samples),
            ("sector_max_bin", self.txt_sector_max_bin),
        ]:
            _restore_text(key, widget)
        if IS_BI_MODE:
            _restore_text("range_bin", self.txt_range_bin)
        sector_min_saved = self._settings.get("sector_min_bin", self._settings.get("sector_zero_bin", None))
        if sector_min_saved is not None:
            self.txt_sector_min_bin.setText(str(sector_min_saved))
        _restore_combo("delay_estimator", self.combo_delay_estimator)
        _restore_combo("local_detector", self.combo_local_detector)
        selected_estimator = self.combo_delay_estimator.currentData()
        if selected_estimator in DELAY_ESTIMATOR_CHOICES:
            delay_estimator_mode = selected_estimator
        if not VIEWER_CONFIG.supports_superresolution:
            delay_estimator_mode = DELAY_ESTIMATOR_FFT
            self.combo_delay_estimator.blockSignals(True)
            self.combo_delay_estimator.setCurrentIndex(
                self.combo_delay_estimator.findData(DELAY_ESTIMATOR_FFT)
            )
            self.combo_delay_estimator.blockSignals(False)
        selected_detector = self.combo_local_detector.currentData()
        if selected_detector in {LOCAL_DETECTOR_CLEAN, LOCAL_DETECTOR_OS_CFAR}:
            local_detector_mode = selected_detector
        if not VIEWER_CONFIG.supports_os_cfar:
            local_detector_mode = LOCAL_DETECTOR_CLEAN
            self.combo_local_detector.blockSignals(True)
            self.combo_local_detector.setCurrentIndex(
                self.combo_local_detector.findData(LOCAL_DETECTOR_CLEAN)
            )
            self.combo_local_detector.blockSignals(False)
        saved_display_channel = s.get("display_channel")
        if saved_display_channel is not None:
            try:
                self.combo_display_channel.setCurrentIndex(int(saved_display_channel))
                self.on_display_channel_changed(self.combo_display_channel.currentIndex())
            except (TypeError, ValueError):
                pass
        # Alignment
        saved_delay = s.get("alignment_delay")
        if saved_delay is not None:
            self.txt_delay.setText(str(saved_delay))
        # Hardware
        saved_strd = s.get("strd")
        if saved_strd is not None:
            self.txt_strd.setText(str(saved_strd))
        saved_tx_gain = s.get("tx_gain")
        if saved_tx_gain is not None:
            self.txt_tx_gain.setText(str(saved_tx_gain))
        saved_rx_gain = s.get("rx_gain")
        if saved_rx_gain is not None:
            self.txt_rx_gain.setText(str(saved_rx_gain))
        saved_cf = s.get("center_freq_ghz")
        if saved_cf is not None:
            self.txt_center_freq_ghz.setText(str(saved_cf))
        saved_as = s.get("ant_spacing_mm")
        if saved_as is not None:
            self.txt_antenna_spacing_mm.setText(str(saved_as))

        show_micro_doppler = IS_BI_MODE and bool(s.get("show_micro_doppler", show_micro_doppler))
        cfar_enabled = bool(s.get("cfar_enabled", cfar_enabled))
        enable_mti = bool(s.get("enable_mti", enable_mti))
        if not args.backend:
            enable_range_window = bool(s.get("enable_range_window", True))
            enable_doppler_window = bool(s.get("enable_doppler_window", True))

            def restore_window(key, combo):
                saved = s.get(key)
                if saved in WINDOWS[:3]:
                    combo.setCurrentIndex(WINDOWS.index(saved))
                combo._parameter_edit.committed.connect(lambda: s.set(key, WINDOWS[combo.currentIndex()]))
                return WINDOWS[combo.currentIndex()]

            range_window_kind = restore_window("range_window_kind", self.range_window_combo)
            doppler_window_kind = restore_window("doppler_window_kind", self.doppler_window_combo)
        if IS_BI_MODE:
            self.btn_md.setChecked(show_micro_doppler)
            self.toggle_micro_doppler()
        self.btn_cfar.setChecked(cfar_enabled)
        self.update_toggle_style(self.btn_mti, enable_mti)
        self.update_toggle_style(self.btn_range_win, enable_range_window)
        self.update_toggle_style(self.btn_doppler_win, enable_doppler_window)

        if not IS_BI_MODE:
            self.txt_velocity_carrier_ghz.setText(str(s.get("velocity_carrier_ghz", "") or ""))
            self.set_velocity_carrier()

        if args.backend:
            self.combo_delay_estimator.setCurrentIndex(
                self.combo_delay_estimator.findData(DELAY_ESTIMATOR_FFT)
            )
            self.combo_local_detector.setCurrentIndex(
                self.combo_local_detector.findData(LOCAL_DETECTOR_OS_CFAR)
            )
        # Apply restored processing/display values after all widgets are populated.
        if not args.backend:
            if IS_BI_MODE:
                self.set_range_bin()
            self.set_delay_fft_size()
            self.set_doppler_fft_size()
        self.set_delay_view_bins()
        self.set_doppler_view_bins()
        self.apply_delay_doppler_display_db_range()
        self.apply_micro_doppler_display_db_range()
        if not args.backend:
            self.apply_superres_settings()
            if self.combo_local_detector.currentData() == LOCAL_DETECTOR_CLEAN:
                self.apply_local_cfar_settings()
                self.apply_clean_settings()
            else:
                self.apply_clean_settings()
                self.apply_local_cfar_settings()
            self.apply_target_cluster_settings()
        self.set_target_sector_range()
        self.refresh_detector_controls(force=True)
        self._apply_mode_visibility()
        # Section collapsed states
        for name, section in self.sections.items():
            collapsed = s.get(f"section_{name}_collapsed")
            if collapsed is not None:
                section.set_collapsed(bool(collapsed))

    def _connect_settings_persistence(self):
        """Wire widget changes to auto-save settings."""
        s = self._settings

        def _sv(key, widget, coerce=None):
            def save():
                value = widget.text()
                s.set(key, coerce(value) if coerce else value)

            widget.textChanged.connect(lambda: None if is_editing(widget) else save())
            if hasattr(widget, "_parameter_edit"):
                widget._parameter_edit.committed.connect(save)
            else:
                widget.editingFinished.connect(save)

        def _save_detector_choice():
            s.set("local_detector", self.combo_local_detector.currentData())
            s.set("enable_range_window", enable_range_window)
            s.set("enable_doppler_window", enable_doppler_window)

        if IS_BI_MODE:
            _sv("range_bin", self.txt_range_bin)
        _sv("delay_fft", self.txt_delay_fft)
        _sv("doppler_fft", self.txt_doppler_fft)
        _sv("delay_view", self.txt_delay_view)
        _sv("doppler_view", self.txt_doppler_view)
        _sv("rd_db_min", self.txt_delay_doppler_db_min)
        _sv("rd_db_max", self.txt_delay_doppler_db_max)
        _sv(self._md_db_key + "_db_min", self.txt_micro_doppler_db_min)
        _sv(self._md_db_key + "_db_max", self.txt_micro_doppler_db_max)
        _sv("superres_peak_rel", self.txt_superres_peak_rel)
        _sv("cfar_rank", self.txt_local_cfar_rank)
        _sv("cfar_train_d", self.txt_local_cfar_train_d)
        _sv("cfar_train_r", self.txt_local_cfar_train_r)
        _sv("cfar_guard_d", self.txt_local_cfar_guard_d)
        _sv("cfar_guard_r", self.txt_local_cfar_guard_r)
        _sv("cfar_suppress_d", self.txt_local_cfar_suppress_d)
        _sv("cfar_suppress_r", self.txt_local_cfar_suppress_r)
        _sv("cfar_alpha", self.txt_local_cfar_alpha)
        _sv("cfar_min_range", self.txt_local_cfar_min_range)
        _sv("cfar_min_power", self.txt_local_cfar_min_power)
        _sv("cfar_dc_excl", self.txt_local_cfar_dc_excl)
        _sv("clean_loop_gain", self.txt_clean_loop_gain)
        _sv("clean_max_targets", self.txt_clean_max_targets)
        _sv("clean_min_range", self.txt_clean_min_range)
        _sv("clean_min_power", self.txt_clean_min_power)
        _sv("clean_dc_excl", self.txt_clean_dc_excl)
        _sv("dbscan_min_samples", self.txt_cluster_min_samples)
        _sv("sector_min_bin", self.txt_sector_min_bin)
        _sv("sector_max_bin", self.txt_sector_max_bin)
        _sv("alignment_delay", self.txt_delay)
        _sv("strd", self.txt_strd)
        _sv("tx_gain", self.txt_tx_gain)
        _sv("rx_gain", self.txt_rx_gain)
        _sv("center_freq_ghz", self.txt_center_freq_ghz)
        _sv("ant_spacing_mm", self.txt_antenna_spacing_mm)

        self.combo_delay_estimator._parameter_edit.committed.connect(
            lambda: s.set("delay_estimator", self.combo_delay_estimator.currentData())
        )
        self.combo_local_detector._parameter_edit.committed.connect(_save_detector_choice)
        self.combo_display_channel._parameter_edit.committed.connect(
            lambda: s.set("display_channel", self.combo_display_channel.currentIndex())
        )
        if IS_BI_MODE:
            self.btn_md.clicked.connect(lambda: s.set("show_micro_doppler", self.btn_md.isChecked()))
        self.btn_cfar.clicked.connect(lambda: s.set("cfar_enabled", self.btn_cfar.isChecked()))
        self.btn_mti.clicked.connect(lambda: s.set("enable_mti", enable_mti))
        if not args.backend:
            self.btn_range_win.clicked.connect(lambda: s.set("enable_range_window", enable_range_window))
            self.btn_doppler_win.clicked.connect(
                lambda: s.set("enable_doppler_window", enable_doppler_window)
            )

        # Persist section collapsed states on toggle
        for sec_name, sec_attr in self.sections.items():
            sec_attr.header_button().clicked.connect(
                lambda _checked, n=sec_name, sec=sec_attr: s.set(f"section_{n}_collapsed", sec.is_collapsed())
            )

    def _compute_control_panel_width(self):
        # Prioritize control usability on small screens: reserve more width for the right panel.
        dynamic_width = int(self.width() * 0.45)
        return max(self._control_panel_min_width, min(self._control_panel_max_width, dynamic_width))

    def _control_scroll_width(self):
        frame_width = self.control_scroll.frameWidth() * 2
        scrollbar_width = self.control_scroll.verticalScrollBar().sizeHint().width()
        return self._control_panel_width + frame_width + scrollbar_width

    def _apply_control_panel_width(self):
        self._control_panel_width = self._compute_control_panel_width()
        self._status_label_text_width = max(
            self._scale_px(180), self._control_panel_width - self._scale_px(24)
        )
        self.control_panel.setFixedWidth(self._control_panel_width)
        self.control_scroll.setFixedWidth(self._control_scroll_width())
        for lbl in self._status_labels:
            lbl.setFixedWidth(self._status_label_text_width)
            source_text = lbl.toolTip() if lbl.toolTip() else lbl.text()
            self._set_status_label_text(lbl, source_text)

    def _set_status_label_text(self, label, text):
        elided = label.fontMetrics().elidedText(
            text, QtCore.Qt.TextElideMode.ElideRight, self._status_label_text_width
        )
        label.setText(elided)
        label.setToolTip(text)

    def connect_backend(self):
        host = self.txt_backend_host.text().strip() or "127.0.0.1"
        self.txt_backend_host.setText(host)
        self.btn_connect_backend.setEnabled(False)
        try:
            self.rd_cutoff.setEnabled(False)
            reconnect_backend(host, self.main_port.value())
            self._last_stream_update = None
            self._connecting_since = time.monotonic()
            self._last_backend_params = None
            self._settings.set("host", HOST)
            self._settings.set("control_port", args.control_port)
            self._settings.save_now()
            if self.md_controls:
                self.md_controls.follow(HOST, display_channel, session.ports, reconnect=True)
            self._set_status_label_text(self.lbl_sender, f"Sender: {host}:{args.control_port}")
            self._set_status_label_text(self.lbl_params, "Params: waiting...")
            self._set_status_label_text(self.lbl_status, f"Status: Connecting to {host}...")
        except zmq.ZMQError as exc:
            self._set_status_label_text(self.lbl_status, f"Connection failed: {exc}")
        finally:
            self.btn_connect_backend.setEnabled(True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_control_panel_width()

    def update_toggle_style(self, btn, state):
        set_button_active(btn, state)

    def _enforce_clean_window_policy(self, announce=False):
        global enable_range_window, enable_doppler_window
        if args.backend:
            return False
        for combo in (self.range_window_combo, self.doppler_window_combo):
            combo.setEnabled(not local_clean_disables_windows())
        if not local_clean_disables_windows():
            self.btn_range_win.setEnabled(True)
            self.btn_doppler_win.setEnabled(True)
            self.btn_range_win.setToolTip("")
            self.btn_doppler_win.setToolTip("")
            self.update_toggle_style(self.btn_range_win, enable_range_window)
            self.update_toggle_style(self.btn_doppler_win, enable_doppler_window)
            return False

        changed = False
        if enable_range_window:
            enable_range_window = False
            changed = True
        if enable_doppler_window:
            enable_doppler_window = False
            changed = True
        self.btn_range_win.setEnabled(False)
        self.btn_doppler_win.setEnabled(False)
        self.btn_range_win.setToolTip("Disabled in Local CLEAN mode")
        self.btn_doppler_win.setToolTip("Disabled in Local CLEAN mode")
        self.update_toggle_style(self.btn_range_win, False)
        self.update_toggle_style(self.btn_doppler_win, False)
        if changed and announce:
            print("Local CLEAN forces Range Window and Doppler Window OFF")
        return changed

    def apply_superres_settings(self):
        global superres_peak_rel_threshold_db
        try:
            superres_peak_rel_threshold_db = float(self.txt_superres_peak_rel.text())
            self.txt_superres_peak_rel.setText(f"{superres_peak_rel_threshold_db:.1f}")
            self._force_ui_refresh = True
            self._last_rendered_display_key = None
            self._last_top_targets_key = None
            reset_processing_state()
            print(
                "Delay superresolution updated: "
                f"mode={get_delay_estimator_label()} "
                f"peak_rel_threshold_db={superres_peak_rel_threshold_db:.1f}"
            )
        except ValueError:
            print("Invalid Peak Rel Threshold")

    def on_delay_estimator_changed(self, _idx):
        global delay_estimator_mode
        selected = self.combo_delay_estimator.currentData()
        if selected not in DELAY_ESTIMATOR_CHOICES:
            selected = DELAY_ESTIMATOR_FFT
        if delay_estimator_mode == selected:
            return
        delay_estimator_mode = selected
        self.refresh_detector_controls(force=True)
        self._force_ui_refresh = True
        self._last_rendered_display_key = None
        self._last_top_targets_key = None
        reset_processing_state()
        print(f"Delay estimator switched to: {get_delay_estimator_label()}")

    def refresh_detector_controls(self, force=False):
        global delay_estimator_mode, local_detector_mode
        if args.backend:
            if not force:
                return
            delay_estimator_mode = DELAY_ESTIMATOR_FFT
            local_detector_mode = LOCAL_DETECTOR_OS_CFAR
            self.local_detector_selector.hide()
            self.local_clean_controls.hide()
            self.local_os_cfar_controls.show()
            self.btn_cfar.setText(f"Backend OS-CFAR: {'ON' if cfar_enabled else 'OFF'}")
            set_button_active(self.btn_cfar, cfar_enabled)
            return
        if not VIEWER_CONFIG.supports_superresolution:
            delay_estimator_mode = DELAY_ESTIMATOR_FFT
        if not VIEWER_CONFIG.supports_os_cfar:
            local_detector_mode = LOCAL_DETECTOR_CLEAN
        changed_windows = self._enforce_clean_window_policy(announce=force)
        using_superres = delay_estimator_uses_superres()
        if force:
            self.combo_local_detector.blockSignals(True)
            combo_idx = self.combo_local_detector.findData(local_detector_mode)
            if combo_idx >= 0:
                self.combo_local_detector.setCurrentIndex(combo_idx)
            self.combo_local_detector.blockSignals(False)
            self.combo_delay_estimator.blockSignals(True)
            estimator_idx = self.combo_delay_estimator.findData(delay_estimator_mode)
            if estimator_idx >= 0:
                self.combo_delay_estimator.setCurrentIndex(estimator_idx)
            self.combo_delay_estimator.blockSignals(False)
            self.txt_superres_peak_rel.setText(f"{superres_peak_rel_threshold_db:.1f}")
            self.txt_clean_loop_gain.setText(f"{clean_loop_gain:.2f}")
            self.txt_clean_max_targets.setText(str(clean_max_targets))
            self.txt_clean_min_range.setText(str(cfar_min_range_bin))
            self.txt_clean_min_power.setText(f"{clean_min_power_db:.1f}")
            self.txt_clean_dc_excl.setText(str(cfar_dc_exclusion_bins))
        self.lbl_dbscan_eps.setText(f"D={get_dbscan_eps_doppler()} R={get_dbscan_eps_range()}")
        if force:
            self.txt_cluster_min_samples.setText(str(target_dbscan_min_samples))
            self.txt_local_cfar_rank.setText(f"{cfar_os_rank_percent:.0f}")
            self.txt_local_cfar_train_d.setText(str(cfar_train_doppler))
            self.txt_local_cfar_train_r.setText(str(cfar_train_range))
            self.txt_local_cfar_guard_d.setText(str(cfar_guard_doppler))
            self.txt_local_cfar_guard_r.setText(str(cfar_guard_range))
            self.txt_local_cfar_suppress_d.setText(str(cfar_os_suppress_doppler))
            self.txt_local_cfar_suppress_r.setText(str(cfar_os_suppress_range))
            self.txt_local_cfar_alpha.setText(f"{cfar_alpha_db:.2f}")
            self.txt_local_cfar_min_range.setText(str(cfar_min_range_bin))
            self.txt_local_cfar_min_power.setText(f"{cfar_min_power_db:.1f}")
            self.txt_local_cfar_dc_excl.setText(str(cfar_dc_exclusion_bins))
        self.superres_controls.setVisible(VIEWER_CONFIG.supports_superresolution)
        self.local_detector_controls.setVisible(not using_superres)
        self.local_detector_selector.setVisible((not using_superres) and VIEWER_CONFIG.supports_os_cfar)
        self.cluster_controls.setVisible(not using_superres)
        self.btn_cfar.setVisible(not using_superres)
        self.local_clean_controls.setVisible(
            (not using_superres) and local_detector_mode == LOCAL_DETECTOR_CLEAN
        )
        self.local_os_cfar_controls.setVisible(
            (not using_superres)
            and VIEWER_CONFIG.supports_os_cfar
            and local_detector_mode == LOCAL_DETECTOR_OS_CFAR
        )
        detector_label = get_local_detector_label() if not using_superres else get_delay_estimator_label()
        detector_state = cfar_enabled if not using_superres else True
        self.btn_cfar.setText(f"{detector_label}: {'ON' if detector_state else 'OFF'}")
        set_button_active(self.btn_cfar, detector_state)
        if changed_windows:
            reset_processing_state()

    def on_local_detector_changed(self, _idx):
        global local_detector_mode
        if not VIEWER_CONFIG.supports_os_cfar:
            local_detector_mode = LOCAL_DETECTOR_CLEAN
            self.refresh_detector_controls(force=True)
            return
        selected = self.combo_local_detector.currentData()
        if selected not in {LOCAL_DETECTOR_CLEAN, LOCAL_DETECTOR_OS_CFAR}:
            selected = LOCAL_DETECTOR_OS_CFAR
        if local_detector_mode == selected:
            return
        local_detector_mode = selected
        self.refresh_detector_controls(force=True)
        self._force_ui_refresh = True
        self._last_rendered_display_key = None
        self._last_top_targets_key = None
        reset_processing_state()
        print(f"Local detector switched to: {get_local_detector_label()}")

    def refresh_display_button_text(self):
        global display_channel
        n_ch = len(CHANNELS)
        if n_ch <= 0:
            display_channel = 0
            self.combo_display_channel.setEnabled(False)
            self._set_status_label_text(self.lbl_display, "Display: N/A")
            self.phase_curve_plot.setVisible(False)
            self._refresh_phase_calibration_button()
            self._apply_mode_visibility()
            return

        display_channel = max(0, min(display_channel, n_ch - 1))

        if self.combo_display_channel.count() != n_ch:
            self.combo_display_channel.blockSignals(True)
            self.combo_display_channel.clear()
            self.combo_display_channel.addItems([f"CH{i + 1}" for i in range(n_ch)])
            self.combo_display_channel.blockSignals(False)

        if (
            not is_editing(self.combo_display_channel)
            and self.combo_display_channel.currentIndex() != display_channel
        ):
            self.combo_display_channel.blockSignals(True)
            self.combo_display_channel.setCurrentIndex(display_channel)
            self.combo_display_channel.blockSignals(False)

        self.combo_display_channel.setEnabled(n_ch > 1)
        self.phase_curve_plot.setVisible(self._angle_ui_available())
        self._refresh_phase_calibration_button()
        self._set_status_label_text(self.lbl_display, f"Display: CH{display_channel + 1}")
        self._apply_mode_visibility()

    def _get_display_channel_runtime(self):
        if not CHANNELS:
            return None
        ch_idx = max(0, min(display_channel, len(CHANNELS) - 1))
        return CHANNELS[ch_idx]

    def on_display_channel_changed(self, idx):
        global display_channel
        if idx < 0 or idx >= len(CHANNELS):
            return
        display_channel = idx
        if self.md_controls and self.md_controls.panel.client:
            self.md_controls.follow(HOST, display_channel, session.ports)
        self._force_ui_refresh = True
        self.refresh_display_button_text()
        print(f"Display channel switched to CH{display_channel + 1}")

    def set_range_bin(self):
        global selected_range_bin
        try:
            ch = self._get_display_channel_runtime()
            if ch is not None:
                max_range_bin = get_viewer_params(ch).max_range_bin() - 1
                if not args.backend:
                    max_range_bin = (
                        max(get_processing_range_fft_size(), get_viewer_params(ch).active_cols) - 1
                    )
            else:
                max_range_bin = get_display_range_bin_limit() - 1
            val = max(0, min(max_range_bin, int(self.txt_range_bin.text())))
            selected_range_bin = val
            self.txt_range_bin.setText(str(val))
            if args.backend:
                send_shared_control_command(b"MDRB", val)
                return
            for ch in CHANNELS:
                with ch.micro_lock:
                    ch.micro_doppler_buffer.clear()
            print(f"Range bin set to: {val} (all channel MD buffers cleared)")
        except ValueError:
            print("Invalid range bin")

    def set_md_fft_size(self):
        points = int(self.md_fft.currentText())
        if args.backend:
            send_shared_control_command(b"MDFT", points)
        else:
            session.md_fft_size = points
            self._settings.set("md_fft_size", points)

    def set_delay_padding(self, multiplier):
        ch = self._get_display_channel_runtime()
        if ch is None or not get_viewer_params(ch).is_dense_range_doppler():
            self.dd_fft_status.setText(f"Waiting for the {BACKEND_ROLE} grid")
            return
        points = get_viewer_params(ch).range_fft_size * multiplier
        self.txt_delay_fft.setText(str(points if multiplier > 1 else 0))
        self.set_backend_grid(0)

    def describe_backend_grid(self, params, grid):
        r, d = backend_frames.fft_geometry(params, grid)
        self.dd_fft_status.setText(
            f"Viewer FFT {r} × {d} · {BACKEND_ROLE} {params.range_fft_size} × {params.doppler_fft_size} · 0 = native"
            f"\n{r / params.range_fft_size:g} DD range bins per {BACKEND_ROLE} MD bin"
        )

    def set_backend_grid(self, axis):
        ch = self._get_display_channel_runtime()
        if ch is None or not get_viewer_params(ch).is_dense_range_doppler():
            self.dd_fft_status.setText(f"Waiting for the {BACKEND_ROLE} grid")
            return
        grid = list(session.backend_grid)
        try:
            grid[axis] = int((self.txt_delay_fft, self.txt_doppler_fft)[axis].text())
            self.describe_backend_grid(get_viewer_params(ch), grid)
        except ValueError as exc:
            self.dd_fft_status.setText(str(exc))
            return
        session.backend_grid = tuple(grid)
        self._settings.set("viewer_fft", grid)

    def set_delay_fft_size(self):
        global PROCESS_RANGE_FFT_SIZE
        if args.backend:
            self.set_backend_grid(0)
            return
        try:
            PROCESS_RANGE_FFT_SIZE = max(1, int(self.txt_delay_fft.text()))
            self.txt_delay_fft.setText(str(PROCESS_RANGE_FFT_SIZE))
            reset_processing_state()
            print(f"Delay FFT size set to: {PROCESS_RANGE_FFT_SIZE}")
        except ValueError:
            print("Invalid delay FFT size")

    def set_doppler_fft_size(self):
        global PROCESS_DOPPLER_FFT_SIZE
        if args.backend:
            self.set_backend_grid(1)
            return
        try:
            PROCESS_DOPPLER_FFT_SIZE = max(1, int(self.txt_doppler_fft.text()))
            self.txt_doppler_fft.setText(str(PROCESS_DOPPLER_FFT_SIZE))
            next_processing_generation()
            print(f"Doppler FFT size set to: {PROCESS_DOPPLER_FFT_SIZE}")
        except ValueError:
            print("Invalid doppler FFT size")

    def set_delay_view_bins(self):
        global DISPLAY_RANGE_BIN_LIMIT
        try:
            DISPLAY_RANGE_BIN_LIMIT = max(1, int(self.txt_delay_view.text()))
            self.txt_delay_view.setText(str(DISPLAY_RANGE_BIN_LIMIT))
            next_processing_generation()
            print(f"Delay display bins set to: {DISPLAY_RANGE_BIN_LIMIT}")
        except ValueError:
            print("Invalid delay display bins")

    def set_doppler_view_bins(self):
        global DISPLAY_DOPPLER_BIN_LIMIT
        try:
            DISPLAY_DOPPLER_BIN_LIMIT = max(1, int(self.txt_doppler_view.text()))
            self.txt_doppler_view.setText(str(DISPLAY_DOPPLER_BIN_LIMIT))
            next_processing_generation()
            print(f"Doppler display bins set to: {DISPLAY_DOPPLER_BIN_LIMIT}")
        except ValueError:
            print("Invalid doppler display bins")

    def apply_delay_doppler_display_db_range(self):
        global DISPLAY_RD_DB_MIN, DISPLAY_RD_DB_MAX
        try:
            DISPLAY_RD_DB_MIN, DISPLAY_RD_DB_MAX = sanitize_display_db_range(
                self.txt_delay_doppler_db_min.text(),
                self.txt_delay_doppler_db_max.text(),
            )
            self.txt_delay_doppler_db_min.setText(f"{DISPLAY_RD_DB_MIN:.1f}")
            self.txt_delay_doppler_db_max.setText(f"{DISPLAY_RD_DB_MAX:.1f}")
            levels = get_delay_doppler_display_db_range()
            self.rd_img.setLevels(levels)
            self.rd_colorbar.setLevels(values=levels)
            self._force_ui_refresh = True
            self._last_rendered_display_key = None
            print(f"Delay Doppler dB range set to: {DISPLAY_RD_DB_MIN:.1f} to {DISPLAY_RD_DB_MAX:.1f}")
        except ValueError:
            print("Invalid Delay Doppler dB range")

    def apply_micro_doppler_display_db_range(self):
        global DISPLAY_MD_DB_MIN, DISPLAY_MD_DB_MAX
        try:
            DISPLAY_MD_DB_MIN, DISPLAY_MD_DB_MAX = sanitize_display_db_range(
                self.txt_micro_doppler_db_min.text(),
                self.txt_micro_doppler_db_max.text(),
            )
            self.txt_micro_doppler_db_min.setText(f"{DISPLAY_MD_DB_MIN:.1f}")
            self.txt_micro_doppler_db_max.setText(f"{DISPLAY_MD_DB_MAX:.1f}")
            levels = get_micro_doppler_display_db_range()
            self.md_img.setLevels(levels)
            self.md_colorbar.setLevels(values=levels)
            self._force_ui_refresh = True
            self._last_rendered_display_key = None
            print(f"MicroDoppler dB range set to: {DISPLAY_MD_DB_MIN:.1f} to {DISPLAY_MD_DB_MAX:.1f}")
        except ValueError:
            print("Invalid MicroDoppler dB range")

    def _capture_updated(self):
        pic = self.md_controls.panel.picture
        self._set_status_label_text(
            self.lbl_buffer,
            f"Micro-Doppler · CH{display_channel + 1} · waiting"
            if pic is None
            else f"Independent MD · CH{display_channel + 1} · Capture {pic.capture} · Bin {pic.bin} · {pic.db.shape[0]} × {pic.db.shape[1]}"
            + (f" · Doppler reference {pic.shift_hz:+.1f} Hz" if pic.cancel_center else ""),
        )
        if pic is not None and "md" in self._fit_pending:
            self.fit_spectrum_levels(initial=True, target="md")

    def toggle_micro_doppler(self):
        global show_micro_doppler
        show_micro_doppler = self.btn_md.isChecked()
        if args.sim_config or args.backend:
            self.md_plot.setVisible(show_micro_doppler)
            self.lbl_buffer.setVisible(show_micro_doppler)
        self.btn_md.setText(f"Micro-Doppler: {'ON' if show_micro_doppler else 'OFF'}")

    def toggle_cfar(self):
        global cfar_enabled
        cfar_enabled = self.btn_cfar.isChecked()
        self.refresh_detector_controls(force=True)
        self._force_ui_refresh = True
        self._last_rendered_display_key = None
        self._last_top_targets_key = None
        if not cfar_enabled:
            for ch in CHANNELS:
                if isinstance(ch.current_display_data, dict):
                    ch.current_display_data["cfar_points"] = np.empty((0, 2), dtype=np.int32)
                    ch.current_display_data["detected_points"] = np.empty((0, 2), dtype=np.int32)
                    ch.current_display_data["cluster_points"] = np.empty((0, 2), dtype=np.int32)
                    ch.current_display_data["target_clusters"] = []
                    ch.current_display_data["detected_targets"] = []
            self.rd_cfar_marker.setData([], [])

    def apply_clean_settings(self):
        global clean_loop_gain, clean_max_targets, clean_min_power_db
        global cfar_min_range_bin, cfar_dc_exclusion_bins
        try:
            clean_loop_gain = float(np.clip(float(self.txt_clean_loop_gain.text()), 1e-3, 1.0))
            clean_max_targets = max(1, int(self.txt_clean_max_targets.text()))
            cfar_min_range_bin = max(0, int(self.txt_clean_min_range.text()))
            cfar_dc_exclusion_bins = max(0, int(self.txt_clean_dc_excl.text()))
            clean_min_power_db = float(self.txt_clean_min_power.text())

            self.txt_clean_loop_gain.setText(f"{clean_loop_gain:.2f}")
            self.txt_clean_max_targets.setText(str(clean_max_targets))
            self.txt_clean_min_range.setText(str(cfar_min_range_bin))
            self.txt_clean_dc_excl.setText(str(cfar_dc_exclusion_bins))
            self.txt_clean_min_power.setText(f"{clean_min_power_db:.1f}")
            reset_processing_state()
            print(
                "Local CLEAN updated: "
                f"loop_gain={clean_loop_gain:.2f} "
                f"max_targets={clean_max_targets} "
                f"min_range={cfar_min_range_bin} "
                f"min_power_db={clean_min_power_db:.1f} "
                f"dc_excl={cfar_dc_exclusion_bins}"
            )
        except ValueError:
            print("Invalid local CLEAN settings")

    def set_refresh_limit(self, fps):
        self.timer.setInterval((1000 + fps - 1) // fps)
        if self.md_controls:
            self.md_controls.panel.display_timer.setInterval(self.timer.interval())
        self._settings.set("refresh_limit", fps)

    def change_backend_overlay(self, index):
        self._overlay_index = index
        self._settings.set("overlay_mode", index)
        self._last_rendered_display_key = None
        self._force_ui_refresh = True

    def fit_spectrum_levels(self, *, initial=False, target=None):
        ch = self._get_display_channel_runtime()
        if ch is None:
            return
        for key, low, high, apply in (
            (
                "rd",
                self.txt_delay_doppler_db_min,
                self.txt_delay_doppler_db_max,
                self.apply_delay_doppler_display_db_range,
            ),
            (
                "md",
                self.txt_micro_doppler_db_min,
                self.txt_micro_doppler_db_max,
                self.apply_micro_doppler_display_db_range,
            ),
        ):
            if target is not None and key != target:
                continue
            if initial and key not in self._fit_pending:
                continue
            if initial and (low.isModified() or high.isModified()):
                self._fit_pending.discard(key)
                continue
            data = (
                self.md_controls.data if key == "md" and not IS_BI_MODE else ch.current_display_data.get(key)
            )
            if data is None:
                continue
            finite = data[np.isfinite(data)]
            if finite.size and np.ptp(finite) > 0:
                self._fit_pending.discard(key)
                floor, peak = np.percentile(finite, [5, 99.99])
                low.setText(f"{floor:.1f}")
                high.setText(f"{max(peak, floor + 1):.1f}")
                apply()

    def apply_backend_cfar(self):
        fields = {
            key: getattr(self, "txt_local_cfar_" + key).text() for key, _, _ in backend_frames.CFAR_FIELDS
        }
        try:
            commands = backend_frames.cfar_commands(fields)
        except ValueError as exc:
            self.backend_feedback.setText(f"Invalid OS-CFAR settings: {exc}")
            return
        for command, value in commands:
            send_shared_control_command(command, value)
        for key, _, _ in backend_frames.CFAR_FIELDS:
            getattr(self, "txt_local_cfar_" + key).setModified(False)
        self.backend_feedback.setText("OS-CFAR update requested")
        request_shared_viewer_params()

    def apply_local_cfar_settings(self):
        global cfar_train_doppler, cfar_train_range
        global cfar_guard_doppler, cfar_guard_range
        global cfar_alpha_db, cfar_min_range_bin, cfar_dc_exclusion_bins, cfar_min_power_db
        global cfar_os_rank_percent, cfar_os_suppress_doppler, cfar_os_suppress_range
        try:
            cfar_os_rank_percent = float(np.clip(float(self.txt_local_cfar_rank.text()), 0.0, 100.0))
            cfar_train_doppler = max(0, int(self.txt_local_cfar_train_d.text()))
            cfar_train_range = max(0, int(self.txt_local_cfar_train_r.text()))
            cfar_guard_doppler = max(0, int(self.txt_local_cfar_guard_d.text()))
            cfar_guard_range = max(0, int(self.txt_local_cfar_guard_r.text()))
            cfar_os_suppress_doppler = max(0, int(self.txt_local_cfar_suppress_d.text()))
            cfar_os_suppress_range = max(0, int(self.txt_local_cfar_suppress_r.text()))
            cfar_alpha_db = float(self.txt_local_cfar_alpha.text())
            cfar_min_range_bin = max(0, int(self.txt_local_cfar_min_range.text()))
            cfar_dc_exclusion_bins = max(0, int(self.txt_local_cfar_dc_excl.text()))
            cfar_min_power_db = float(self.txt_local_cfar_min_power.text())

            self.txt_local_cfar_rank.setText(f"{cfar_os_rank_percent:.0f}")
            self.txt_local_cfar_train_d.setText(str(cfar_train_doppler))
            self.txt_local_cfar_train_r.setText(str(cfar_train_range))
            self.txt_local_cfar_guard_d.setText(str(cfar_guard_doppler))
            self.txt_local_cfar_guard_r.setText(str(cfar_guard_range))
            self.txt_local_cfar_suppress_d.setText(str(cfar_os_suppress_doppler))
            self.txt_local_cfar_suppress_r.setText(str(cfar_os_suppress_range))
            self.lbl_dbscan_eps.setText(f"D={get_dbscan_eps_doppler()} R={get_dbscan_eps_range()}")
            self.txt_local_cfar_alpha.setText(f"{cfar_alpha_db:.2f}")
            self.txt_local_cfar_min_range.setText(str(cfar_min_range_bin))
            self.txt_local_cfar_dc_excl.setText(str(cfar_dc_exclusion_bins))
            self.txt_local_cfar_min_power.setText(f"{cfar_min_power_db:.1f}")
            reset_processing_state()
            print(
                "Local OS-CFAR updated: "
                f"rank={cfar_os_rank_percent:.0f}% "
                f"train=({cfar_train_doppler},{cfar_train_range}) "
                f"guard=({cfar_guard_doppler},{cfar_guard_range}) "
                f"suppress=({cfar_os_suppress_doppler},{cfar_os_suppress_range}) "
                f"alpha_db={cfar_alpha_db:.2f} "
                f"min_range={cfar_min_range_bin} min_power_db={cfar_min_power_db:.1f} "
                f"dc_excl={cfar_dc_exclusion_bins}"
            )
        except ValueError:
            print("Invalid local OS-CFAR settings")

    def apply_target_cluster_settings(self):
        global target_dbscan_min_samples
        try:
            target_dbscan_min_samples = max(1, int(self.txt_cluster_min_samples.text()))
            self.lbl_dbscan_eps.setText(f"D={get_dbscan_eps_doppler()} R={get_dbscan_eps_range()}")
            self.txt_cluster_min_samples.setText(str(target_dbscan_min_samples))

            for ch in CHANNELS:
                if isinstance(ch.current_display_data, dict):
                    ch.current_display_data.pop("target_clusters", None)
                    ch.current_display_data.pop("cluster_points", None)
            self._last_top_targets_key = None
            self._force_ui_refresh = True
            reset_processing_state()
            print(
                "DBSCAN settings updated: "
                f"eps_doppler={get_dbscan_eps_doppler()} "
                f"eps_range={get_dbscan_eps_range()} "
                f"min_samples={target_dbscan_min_samples}"
            )
        except ValueError:
            print("Invalid DBSCAN settings")

    def apply_alignment(self):
        try:
            send_alignment_command(int(self.txt_delay.text()))
        except ValueError:
            print("Invalid alignment value")

    def set_frame_decimation(self):
        send_shared_control_command(b"FDEC", self.spin_frame_decimation.value())
        request_shared_viewer_params()

    def set_strd(self):
        self.txt_strd.setModified(False)
        send_strd_command(self.txt_strd.text())

    def set_tx_gain(self):
        send_tx_gain_command(self.txt_tx_gain.text())

    def set_rx_gain(self):
        send_rx_gain_command(self.txt_rx_gain.text())

    def set_velocity_carrier(self):
        """Apply a display-only monostatic carrier, independent of backend tuning."""
        if IS_BI_MODE:
            return
        try:
            carrier = parse_velocity_carrier_ghz(self.txt_velocity_carrier_ghz.text())
        except ValueError:
            self.lbl_velocity_carrier_error.setText(
                "Enter a finite positive RF carrier in GHz, or leave blank for Hz. Previous setting retained."
            )
            self.lbl_velocity_carrier_error.show()
            return
        self.velocity_carrier_hz = carrier
        self.lbl_velocity_carrier_error.clear()
        self.lbl_velocity_carrier_error.hide()
        self._settings.set("velocity_carrier_ghz", "" if carrier is None else format(carrier / 1e9, ".12g"))
        self._settings.save_now()
        self._last_top_targets_key = None
        self._force_ui_refresh = True
        self._set_spectrum_titles()

    def _position_strongest_target_label(self, *_args):
        view = self.rd_plot.getViewBox()
        x_range, y_range = view.viewRange()
        dx, dy = view.viewPixelSize()
        self.strongest_target_label.setPos(x_range[1] - 8 * dx, y_range[1] - 8 * dy)

    def _set_spectrum_titles(self, strongest=None, range_scale=1.0, range_unit="m"):
        """Show the strongest return in a separate top-right plot annotation."""
        carrier_hz = None if IS_BI_MODE else self.velocity_carrier_hz
        base = "Range-Velocity Spectrum" if carrier_hz is not None else "Range-Doppler Spectrum"
        axis_label = "Radial Velocity (m/s)" if carrier_hz is not None else "Doppler Frequency (Hz)"
        if getattr(self, "_spectrum_title", None) != base:
            self._spectrum_title = base
            self.rd_plot.setLabel("bottom", axis_label)
            self.md_plot.setLabel("left", axis_label)
            self.rd_plot.setTitle(base)
            self.md_plot.setTitle(
                "Micro-Velocity Spectrum" if carrier_hz is not None else "Micro-Doppler Spectrum"
            )
        if IS_BI_MODE:
            delay = (
                f"{strongest['range_idx'] * range_scale:.2f} ns"
                if strongest is not None and range_unit == "ns"
                else "N/A ns"
            )
            doppler = f"{strongest['doppler_hz']:+.2f} Hz" if strongest is not None else "N/A Hz"
            summary = f"Strongest Target\nDelay: {delay}\nf_D: {doppler}"
        elif strongest is None:
            motion_label = "v_r: N/A m/s" if self.velocity_carrier_hz is not None else "f_D: N/A Hz"
            summary = f"Strongest Target\nR: N/A m\n{motion_label}"
        else:
            # Match the main plot's origin, independently of the sector-view offset.
            distance = strongest["range_idx"] * range_scale
            motion = format_doppler_readout(strongest["doppler_hz"], self.velocity_carrier_hz, precision=1)
            summary = f"Strongest Target\nR: {distance:.2f} {range_unit}\n{motion.replace('=', ': ', 1)}"
        self.strongest_target_label.setText(summary, color="#facc15")
        self._position_strongest_target_label()

    def _target_doppler_hz(self, latest_disp, doppler_idx):
        """Convert a detected image row using the displayed frame's FFT geometry."""
        axes = physical_axes(
            latest_disp["viewer_params"], latest_disp["range_fft_size"], latest_disp["doppler_fft_size"]
        )
        rows = latest_disp["rd"].shape[0]
        factor, offset = display_doppler_mapping(
            latest_disp["source_doppler_rows"],
            latest_disp["display_doppler_bins"],
            rows,
            latest_disp["display_downsample"],
            axes.doppler_bin_hz,
        )
        return (doppler_idx - rows / 2.0) * factor + offset

    def _target_doppler_text(self, latest_disp, doppler_idx):
        return format_doppler_readout(
            self._target_doppler_hz(latest_disp, doppler_idx), self.velocity_carrier_hz
        )

    def set_center_freq(self):
        try:
            freq_ghz = float(self.txt_center_freq_ghz.text())
            if freq_ghz <= 0.0:
                raise ValueError
            self.center_freq_hz = freq_ghz * 1e9
            print(f"AoA center frequency set to {freq_ghz:.6f} GHz")
            self._last_top_targets_key = None
            ch = self._get_display_channel_runtime()
            latest_disp = ch.current_display_data if ch is not None else None
            self.update_top_targets_text(ch, latest_disp)
            self.update_phase_probe_text()
        except ValueError:
            print(f"Invalid center frequency: {self.txt_center_freq_ghz.text()}")
            self.txt_center_freq_ghz.setText(f"{self.center_freq_hz / 1e9:.6f}")

    def set_antenna_spacing(self):
        try:
            spacing_mm = float(self.txt_antenna_spacing_mm.text())
            if spacing_mm <= 0.0:
                raise ValueError
            self.antenna_spacing_m = spacing_mm * 1e-3
            print(f"AoA antenna spacing set to {spacing_mm:.3f} mm")
            self.update_phase_probe_text()
        except ValueError:
            print(f"Invalid antenna spacing: {self.txt_antenna_spacing_mm.text()}")
            self.txt_antenna_spacing_mm.setText(f"{self.antenna_spacing_m * 1e3:.3f}")

    def set_target_sector_range(self):
        try:
            min_bin = max(0, int(self.txt_sector_min_bin.text()))
            max_bin = max(1, int(self.txt_sector_max_bin.text()))
            self.target_sector_min_range_bin = min_bin
            self.target_sector_max_range_bins = max_bin
            self.txt_sector_min_bin.setText(str(self.target_sector_min_range_bin))
            self.txt_sector_max_bin.setText(str(self.target_sector_max_range_bins))
            self._settings.set("sector_min_bin", str(self.target_sector_min_range_bin))
            self._settings.set("sector_max_bin", str(self.target_sector_max_range_bins))
            self._settings.save_now()
            print(
                "Target sector range updated: "
                f"min_range_bin={self.target_sector_min_range_bin}, "
                f"max_range_bins={self.target_sector_max_range_bins}"
            )
            self._last_top_targets_key = None
            ch = self._get_display_channel_runtime()
            latest_disp = ch.current_display_data if ch is not None else None
            self.update_top_targets_text(ch, latest_disp)
        except ValueError:
            print(
                "Invalid target sector range settings: "
                f"min={self.txt_sector_min_bin.text()} max={self.txt_sector_max_bin.text()}"
            )
            self.txt_sector_min_bin.setText(str(self.target_sector_min_range_bin))
            self.txt_sector_max_bin.setText(str(self.target_sector_max_range_bins))

    def _refresh_phase_calibration_button(self):
        if not hasattr(self, "btn_calibrate"):
            return

        if len(CHANNELS) < 2:
            self.btn_calibrate.setEnabled(False)
            self.btn_calibrate.setText("Calibrate Phase")
            self.btn_calibrate.setStyleSheet("")
            return

        self.btn_calibrate.setEnabled(True)
        if self.phase_calibration_active:
            count = len(self.phase_calibration_samples)
            self.btn_calibrate.setText(f"Stop Calibration ({count}/{self.phase_calibration_target_samples})")
            self.btn_calibrate.setStyleSheet("background-color: #f59e0b;")
        else:
            self.btn_calibrate.setText("Start Phase Calibration")
            self.btn_calibrate.setStyleSheet("")

    def _format_complex_bias_vector(self, bias_vector):
        mags = np.abs(bias_vector)
        phases = np.unwrap(np.angle(bias_vector).astype(np.float64))
        return (
            f"mag={np.array2string(mags, precision=3, separator=',')}, "
            f"phase(rad, CH1-ref)={np.array2string(phases, precision=3, separator=',')}"
        )

    def _reset_phase_calibration_collection(self):
        self.phase_calibration_samples = []
        self.phase_calibration_frame_ids = []
        self.phase_calibration_range_indices = []
        self.phase_calibration_doppler_bins = []
        self.phase_calibration_last_frame_id = None
        self.phase_calibration_last_target_desc = "waiting synchronized target"
        self.phase_calibration_last_range_idx = None
        self.phase_calibration_last_doppler_bin = None

    def _save_phase_calibration_data(
        self,
        status,
        samples,
        frame_ids,
        range_indices,
        doppler_bins,
        inlier_mask,
        threshold,
        bias_vector,
    ):
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        fname = f"./capture/capture_phase_calibration_{status}_{ts}.mat"
        try:
            os.makedirs("./capture", exist_ok=True)
            bias_vec = normalize_channel_bias_vector(bias_vector, len(CHANNELS))
            payload = {
                "status": status,
                "channel_bias_vector": np.asarray(bias_vec, dtype=np.complex128),
                "channel_bias_magnitude": np.abs(bias_vec).astype(np.float64, copy=False),
                "channel_bias_phase_rad": np.unwrap(np.angle(bias_vec).astype(np.float64)),
                "calibration_samples": np.asarray(samples, dtype=np.complex128),
                "calibration_frame_ids": np.asarray(frame_ids, dtype=np.int64),
                "calibration_range_indices": np.asarray(range_indices, dtype=np.int32),
                "calibration_doppler_bins": np.asarray(doppler_bins, dtype=np.float64),
                "calibration_inlier_mask": np.asarray(inlier_mask, dtype=bool),
                "calibration_threshold": np.array(float(threshold), dtype=np.float64),
                "calibration_sample_count": np.array(int(len(samples)), dtype=np.int32),
                "calibration_inlier_count": np.array(int(np.count_nonzero(inlier_mask)), dtype=np.int32),
                "center_freq_hz": np.array(float(self.center_freq_hz), dtype=np.float64),
                "display_channel": np.array(int(display_channel), dtype=np.int32),
                "target_sector_min_range_bin": np.array(
                    int(self.target_sector_min_range_bin), dtype=np.int32
                ),
                "target_sector_max_range_bins": np.array(
                    int(self.target_sector_max_range_bins), dtype=np.int32
                ),
                "range_scale_sample_rate_hz": np.array(
                    float(self.range_scale_sample_rate_hz)
                    if self.range_scale_sample_rate_hz is not None
                    else np.nan,
                    dtype=np.float64,
                ),
            }
            sio.savemat(fname, payload)
            self.phase_calibration_last_saved_path = fname
            print(f"Saved phase calibration data to {fname}")
        except Exception as exc:
            print(f"Error saving phase calibration data: {exc}")

    def _load_phase_calibration_data_from_file(self, path):
        try:
            data = sio.loadmat(path)
        except Exception as exc:
            print(f"Phase calibration auto-load skipped for {path}: {exc}")
            return False

        bias_raw = data.get("channel_bias_vector")
        if bias_raw is None:
            print(f"Phase calibration auto-load skipped for {path}: missing channel_bias_vector")
            return False

        bias_vec = np.asarray(bias_raw, dtype=np.complex128).ravel()
        if bias_vec.size != len(CHANNELS):
            print(
                "Phase calibration auto-load skipped for "
                f"{path}: channel count mismatch ({bias_vec.size} saved vs {len(CHANNELS)} active)"
            )
            return False
        if not np.all(np.isfinite(bias_vec.real)) or not np.all(np.isfinite(bias_vec.imag)):
            print(f"Phase calibration auto-load skipped for {path}: non-finite bias vector")
            return False

        self.channel_bias_vector = normalize_channel_bias_vector(bias_vec, len(CHANNELS))
        self.phase_calibrated = True
        self.phase_calibration_last_saved_path = str(path)

        center_freq_raw = data.get("center_freq_hz")
        if center_freq_raw is not None:
            center_freq_arr = np.asarray(center_freq_raw, dtype=np.float64).ravel()
            if (
                center_freq_arr.size > 0
                and np.isfinite(center_freq_arr[0])
                and float(center_freq_arr[0]) > 0.0
            ):
                self.center_freq_hz = float(center_freq_arr[0])
                if hasattr(self, "txt_center_freq_ghz") and not self.txt_center_freq_ghz.hasFocus():
                    self.txt_center_freq_ghz.setText(f"{self.center_freq_hz / 1e9:.6f}")

        print(
            "Auto-loaded phase calibration from "
            f"{path}: {self._format_complex_bias_vector(self.channel_bias_vector)}"
        )
        return True

    def _auto_load_latest_phase_calibration(self):
        if args.sim_config:
            # Hardware phase offsets would bias the coherent simulated array.
            return False
        repo_root = Path(__file__).resolve().parent.parent
        candidate_dirs = []
        for candidate in [Path.cwd() / "capture", repo_root / "capture"]:
            if candidate not in candidate_dirs:
                candidate_dirs.append(candidate)

        calibration_files = []
        for directory in candidate_dirs:
            if not directory.is_dir():
                continue
            calibration_files.extend(directory.glob("capture_phase_calibration_success_*.mat"))

        if not calibration_files:
            print("Phase calibration auto-load: no saved success files found")
            return False

        seen_paths = set()
        unique_files = []
        for path in sorted(calibration_files, key=lambda item: item.stat().st_mtime, reverse=True):
            path_str = str(path.resolve())
            if path_str in seen_paths:
                continue
            seen_paths.add(path_str)
            unique_files.append(path)

        for path in unique_files:
            if self._load_phase_calibration_data_from_file(path):
                return True

        print("Phase calibration auto-load: no compatible saved calibration found")
        return False

    def _resolve_target_range_axis(self, ch):
        if ch is None or not ch.current_display_data.get("viewer_params"):
            return 1.0, "bin", "waiting for parameters"
        frame = ch.current_display_data
        axes = physical_axes(frame["viewer_params"], frame["range_fft_size"], frame["doppler_fft_size"])
        if not np.isfinite(axes.range_bin_scale):
            return 1.0, "bin", "nonuniform frequency grid: physical delay unavailable"
        return (
            axes.range_bin_scale * frame["display_range_downsample"],
            axes.range_unit,
            "relative to alignment reference",
        )

    def _format_target_sector_scale_text(self, base_scale_text):
        return (
            f"{base_scale_text}; min=R{self.target_sector_min_range_bin}; "
            f"max={self.target_sector_max_range_bins}bin"
        )

    def _target_sector_max_display_range(self, range_scale):
        return max(1.0, float(self.target_sector_max_range_bins) * float(range_scale))

    def _get_target_clusters(self, latest_disp):
        if not latest_disp:
            return []
        detected_targets = latest_disp.get("detected_targets")
        if detected_targets is not None:
            return detected_targets
        clusters = latest_disp.get("target_clusters")
        if clusters is not None:
            return clusters

        rd_data = latest_disp.get("rd")
        detected_points = latest_disp.get("detected_points")
        if detected_points is None:
            detected_points = latest_disp.get("cfar_points")
        if rd_data is None or detected_points is None or len(detected_points) == 0:
            return []

        detector_mode = latest_disp.get("detector_mode", "local_clean")
        if detector_mode == "local_clean" or str(detector_mode).startswith("delay_superres_"):
            clusters = build_direct_targets(
                detected_points,
                rd_data,
                point_strengths_db=latest_disp.get("detected_strengths_db"),
            )
        else:
            clusters = cluster_detected_targets(detected_points, rd_data)
        latest_disp["target_clusters"] = clusters
        return clusters

    def _get_overlay_cluster_points(self, latest_disp):
        if not latest_disp:
            return np.empty((0, 2), dtype=np.int32)
        cluster_points = latest_disp.get("cluster_points")
        if cluster_points is not None:
            return np.asarray(cluster_points, dtype=np.int32)
        clusters = self._get_target_clusters(latest_disp)
        cluster_points = shared_cluster_peak_points(clusters)
        latest_disp["cluster_points"] = cluster_points
        return cluster_points

    def _clear_target_sector_labels(self):
        for item in self.target_sector_label_items:
            self.target_sector_plot.removeItem(item)
        self.target_sector_label_items = []

    def _update_target_sector_background(self, max_range, axis_unit, scale_text):
        max_range = max(1.0, float(max_range))
        key = (max_range, axis_unit, scale_text)
        if key == getattr(self, "_sector_grid", None):
            return
        self._sector_grid = key
        theta = np.deg2rad(np.linspace(-TARGET_SECTOR_HALF_ANGLE_DEG, TARGET_SECTOR_HALF_ANGLE_DEG, 181))
        arc_x = max_range * np.sin(theta)
        arc_y = max_range * np.cos(theta)
        outline_x = np.concatenate(([0.0], arc_x, [0.0]))
        outline_y = np.concatenate(([0.0], arc_y, [0.0]))
        self.target_sector_outline_item.setData(outline_x, outline_y)
        self.target_sector_base_item.setData([-max_range, max_range], [0.0, 0.0])

        ring_fracs = np.linspace(1.0 / TARGET_SECTOR_RANGE_RINGS, 1.0, TARGET_SECTOR_RANGE_RINGS)
        for item, frac in zip(self.target_sector_ring_items, ring_fracs):
            ring_range = max_range * float(frac)
            item.setData(ring_range * np.sin(theta), ring_range * np.cos(theta))

        spoke_angles_deg = (-60.0, -30.0, 0.0, 30.0, 60.0)
        for item, angle_deg in zip(self.target_sector_spoke_items, spoke_angles_deg):
            angle_rad = np.deg2rad(angle_deg)
            item.setData(
                [0.0, max_range * np.sin(angle_rad)],
                [0.0, max_range * np.cos(angle_rad)],
            )

        axis_label = f"Range ({axis_unit})"
        self.target_sector_plot.setLabel("left", axis_label)
        self.target_sector_plot.setLabel("bottom", f"Cross-Range ({axis_unit})")
        self.target_sector_plot.setXRange(-1.08 * max_range, 1.08 * max_range, padding=0.0)
        self.target_sector_plot.setYRange(0.0, 1.08 * max_range, padding=0.0)
        self.target_sector_plot.setTitle(f"Target Sector View [{scale_text}]")

    def _update_target_sector_plot(self, entries, axis_unit, scale_text, range_scale):
        self._clear_target_sector_labels()

        max_range = self._target_sector_max_display_range(range_scale)
        self._update_target_sector_background(max_range=max_range, axis_unit=axis_unit, scale_text=scale_text)

        if not entries:
            self.target_sector_points_item.setData([], [])
            return

        valid_entries = [
            entry
            for entry in entries
            if entry.get("aoa_deg") is not None and float(entry.get("range_value", -1.0)) >= 0.0
        ]
        if not valid_entries:
            self.target_sector_points_item.setData([], [])
            self.target_sector_plot.setTitle(
                f"Target Sector View [{scale_text}; AoA pending or target before min bin]"
            )
            self._sector_grid = None
            return

        valid_entries = valid_entries[:TARGET_SECTOR_POINT_LIMIT]
        spots = []
        for entry in valid_entries:
            theta_rad = np.deg2rad(float(entry["aoa_deg"]))
            radius = float(entry["range_value"])
            x_pos = radius * np.sin(theta_rad)
            y_pos = max(0.0, radius * np.cos(theta_rad))
            color = VIEWER_COLORS["target"] if int(entry["rank"]) == 1 else VIEWER_COLORS["calibrated"]
            spots.append(
                {
                    "pos": (x_pos, y_pos),
                    "size": 16 if int(entry["rank"]) == 1 else 13,
                    "brush": pg.mkBrush(color),
                    "pen": pg.mkPen(VIEWER_COLORS["window"], width=1.2),
                }
            )

            label = pg.TextItem(
                text=f"{int(entry['rank'])}",
                color=VIEWER_COLORS["text"],
                anchor=(0.5, 1.0),
            )
            label.setPos(x_pos, y_pos)
            self.target_sector_plot.addItem(label)
            self.target_sector_label_items.append(label)

        self.target_sector_points_item.setData(spots)

    def _build_top_target_entries(self, ch, latest_disp):
        if ch is None or latest_disp is None:
            return None, "Top Targets: N/A", "bin", "range bin", 1.0

        range_scale, axis_unit, base_scale_text = self._resolve_target_range_axis(ch)
        scale_text = self._format_target_sector_scale_text(base_scale_text)
        clusters = self._get_target_clusters(latest_disp)
        if not clusters:
            return [], "Top Targets: none", axis_unit, scale_text, range_scale

        frame_id = latest_disp.get("frame_id", -1)
        detector_mode = latest_disp.get("detector_mode", "local_clean")
        detector_summary = latest_disp.get("detector_summary") or {}
        detector_label = {
            "local_os_cfar": "local OS-CFAR",
            "local_clean": "local CLEAN",
        }.get(detector_mode, detector_summary.get("mode", detector_mode))
        have_auto_aoa = (
            len(CHANNELS) >= 2
            and self.phase_ready
            and self.synced_frame_id is not None
            and int(frame_id) == int(self.synced_frame_id)
        )

        header = f"Top Targets CH{ch.ch_id + 1} F{frame_id} [{scale_text}]"
        if detector_mode == "backend_os_cfar":
            detector_config_text = f"Backend OS-CFAR · {BACKEND_ROLE} target clusters"
        elif detector_mode == "local_clean":
            detector_config_text = (
                f"Detector={detector_label} | "
                f"Mode=direct targets | "
                f"List={TARGET_TEXT_POINT_LIMIT} Plot={TARGET_SECTOR_POINT_LIMIT}"
            )
        elif str(detector_mode).startswith("delay_superres_"):
            detector_config_text = (
                f"Detector={detector_label} | "
                f"Rows={int(detector_summary.get('rows_processed', 0))}/{int(detector_summary.get('rows_total', 0))} | "
                f"RowsDetected={int(detector_summary.get('rows_detected', 0))} | "
                f"Kmax={int(detector_summary.get('source_count_max', 0))} | "
                f"Thr={float(detector_summary.get('threshold_db', superres_peak_rel_threshold_db)):.1f}dB"
            )
        else:
            detector_config_text = (
                f"Detector={detector_label} | "
                f"OS-Suppress(D,R)=({cfar_os_suppress_doppler},{cfar_os_suppress_range}) | "
                f"DBSCAN(EpsD,EpsR,MinPts)=({get_dbscan_eps_doppler()},{get_dbscan_eps_range()},{target_dbscan_min_samples}) | "
                f"List={TARGET_TEXT_POINT_LIMIT} Plot={TARGET_SECTOR_POINT_LIMIT}"
            )
        lines = [
            header,
            detector_config_text,
        ]
        entries = []
        for rank, cluster in enumerate(clusters[:TARGET_TEXT_POINT_LIMIT], start=1):
            d_idx = int(cluster["peak_doppler_idx"])
            r_idx = int(cluster["peak_range_idx"])
            strength_db = float(cluster["peak_strength_db"])
            fit_d, fit_r = d_idx, r_idx
            if self.fit_peak.isChecked() and detector_mode in ("local_os_cfar", "backend_os_cfar"):
                fit_d, fit_r = fit_rd_peak(latest_disp["rd"], d_idx, r_idx)
            centroid_d = float(cluster["centroid_doppler_idx"])
            centroid_r = float(cluster["centroid_range_idx"])
            relative_range_bins = float(fit_r) - float(self.target_sector_min_range_bin)
            range_value = relative_range_bins * float(range_scale)
            if axis_unit in {"m", "ns"}:
                range_text = f"{range_value:+6.2f}{axis_unit}"
            else:
                range_text = f"{relative_range_bins:+5.0f}bin"

            aoa_deg = None
            aoa_text = "AoA=wait" if len(CHANNELS) >= 2 else "AoA=n/a"
            if have_auto_aoa:
                phase_result = self._compute_phase_vectors_at(d_idx, r_idx)
                if phase_result is not None:
                    aoa_deg, _ = self._estimate_bearing(phase_result[-1])
                    if aoa_deg is not None:
                        aoa_text = f"AoA={aoa_deg:+6.1f}deg"
                    else:
                        aoa_text = "AoA= n/a"

            doppler_text = self._target_doppler_text(latest_disp, fit_d)
            line = (
                f"{rank}. R={r_idx:4d} (rel={range_text}) {doppler_text}"
                f" S={strength_db:6.1f}dB N={int(cluster['cluster_size']):2d}"
                f" C=({centroid_r:5.1f},{centroid_d:5.1f}) {aoa_text}"
            )
            lines.append(line)
            entries.append(
                {
                    "rank": rank,
                    "range_idx": fit_r,
                    "doppler_text": doppler_text,
                    "doppler_hz": self._target_doppler_hz(latest_disp, fit_d),
                    "relative_range_bins": relative_range_bins,
                    "range_value": range_value,
                    "aoa_deg": aoa_deg,
                    "strength_db": strength_db,
                }
            )

        return entries, "\n".join(lines), axis_unit, scale_text, range_scale

    def _format_phase_calibration_status(self):
        count = len(self.phase_calibration_samples)
        status = (
            f"AoA: calibrating {count}/{self.phase_calibration_target_samples}; "
            "walk at 0 deg and keep the moving target dominant"
        )
        if (
            self.phase_calibration_last_range_idx is not None
            and self.phase_calibration_last_doppler_bin is not None
        ):
            status += (
                f"; last {self.phase_calibration_last_target_desc} "
                f"R={self.phase_calibration_last_range_idx},D={self.phase_calibration_last_doppler_bin:+.0f}"
            )
        else:
            status += "; waiting synchronized target"
        if self.phase_calibrated:
            status += " (previous calibration still applied)"
        return status

    def _set_aoa_status_text(self, text):
        if self.phase_calibration_active:
            self._set_status_label_text(self.lbl_aoa_status, self._format_phase_calibration_status())
            return
        self._set_status_label_text(self.lbl_aoa_status, text)

    def _handle_runtime_channel_count_change(self):
        current_count = len(CHANNELS)
        previous_count = self._last_known_channel_count
        self._last_known_channel_count = current_count
        if self.md_controls:
            self.md_controls.panel.recorder.set_channel_count(current_count)

        if self.phase_calibration_active:
            self._cancel_phase_calibration(f"channel count changed to {current_count}")

        self.channel_bias_vector = np.ones(current_count, dtype=np.complex128)
        self.phase_calibrated = False
        self.phase_curve_raw = None
        self.phase_curve_comp = None
        self.phase_target_range_idx = None
        self.phase_target_doppler_idx = None
        self._last_rendered_display_key = None
        self._last_top_targets_key = None
        self._force_ui_refresh = True

        print(
            "Viewer detected channel-count change: "
            f"{previous_count} -> {current_count}; attempting to auto-load matching calibration"
        )
        self._auto_load_latest_phase_calibration()
        self._apply_mode_visibility()

    def _start_phase_calibration(self):
        self.phase_calibration_active = True
        self._reset_phase_calibration_collection()
        self._refresh_phase_calibration_button()
        self._set_aoa_status_text(self._format_phase_calibration_status())
        print(
            "Phase calibration started: "
            f"collecting {self.phase_calibration_target_samples} synchronized complex bias samples while walking at 0 deg"
        )

    def _cancel_phase_calibration(self, reason):
        sample_count = len(self.phase_calibration_samples)
        self.phase_calibration_active = False
        self._reset_phase_calibration_collection()
        self._refresh_phase_calibration_button()
        self._last_top_targets_key = None
        print(f"Phase calibration cancelled: {reason} (collected {sample_count} valid samples)")

    def _finish_phase_calibration(self):
        sample_count = len(self.phase_calibration_samples)
        samples = np.asarray(self.phase_calibration_samples, dtype=np.complex128)
        frame_ids = np.asarray(self.phase_calibration_frame_ids, dtype=np.int64)
        range_indices = np.asarray(self.phase_calibration_range_indices, dtype=np.int32)
        doppler_bins = np.asarray(self.phase_calibration_doppler_bins, dtype=np.float64)
        bias, inlier_mask, threshold = estimate_phase_bias_from_samples(samples, len(CHANNELS))
        self.phase_calibration_active = False
        self._refresh_phase_calibration_button()

        if bias is None or inlier_mask is None:
            if PHASE_CALIBRATION_AUTO_SAVE and sample_count > 0:
                fail_bias = (
                    self.channel_bias_vector
                    if self.phase_calibrated
                    else np.ones(len(CHANNELS), dtype=np.complex128)
                )
                self._save_phase_calibration_data(
                    status="failed",
                    samples=samples,
                    frame_ids=frame_ids,
                    range_indices=range_indices,
                    doppler_bins=doppler_bins,
                    inlier_mask=np.asarray(inlier_mask, dtype=bool)
                    if inlier_mask is not None
                    else np.zeros(sample_count, dtype=bool),
                    threshold=float(threshold) if threshold is not None else np.nan,
                    bias_vector=fail_bias,
                )
            self._reset_phase_calibration_collection()
            print(
                "Phase calibration failed: "
                f"only {sample_count} samples collected but not enough consistent inliers for a stable estimate"
            )
            self.update_phase_probe_text()
            return

        inlier_count = int(np.count_nonzero(inlier_mask))
        outlier_count = int(sample_count - inlier_count)
        self.channel_bias_vector = normalize_channel_bias_vector(bias, len(CHANNELS))
        self.phase_calibrated = True
        if PHASE_CALIBRATION_AUTO_SAVE:
            self._save_phase_calibration_data(
                status="success",
                samples=samples,
                frame_ids=frame_ids,
                range_indices=range_indices,
                doppler_bins=doppler_bins,
                inlier_mask=np.asarray(inlier_mask, dtype=bool),
                threshold=float(threshold),
                bias_vector=self.channel_bias_vector,
            )
        self._reset_phase_calibration_collection()
        self._last_top_targets_key = None
        print(
            "Phase calibration finished: "
            f"{inlier_count}/{sample_count} inliers kept, "
            f"{outlier_count} outliers removed, "
            f"threshold={threshold:.3f}, "
            f"bias(CHx/CH1) {self._format_complex_bias_vector(self.channel_bias_vector)}"
        )
        self.update_phase_probe_text()

    def _collect_phase_calibration_sample(self):
        if not self.phase_calibration_active:
            return
        if not self.phase_ready or self.synced_frame_id is None or self.synced_rd_complex is None:
            return

        frame_id = int(self.synced_frame_id)
        if self.phase_calibration_last_frame_id == frame_id:
            return
        self.phase_calibration_last_frame_id = frame_id

        target = self._select_calibration_target()
        if target is None:
            return

        d_idx, r_idx, target_desc = target
        z = np.asarray([rd[d_idx, r_idx] for rd in self.synced_rd_complex], dtype=np.complex128)
        if z.shape[0] != len(CHANNELS):
            return
        if not np.all(np.isfinite(z.real)) or not np.all(np.isfinite(z.imag)):
            return
        if np.abs(z[0]) <= 1e-12:
            return

        doppler_bin = self.rd_doppler_min + int(d_idx)
        sample = z / z[0]
        sample[0] = 1.0 + 0.0j
        self.phase_calibration_samples.append(sample.copy())
        self.phase_calibration_frame_ids.append(frame_id)
        self.phase_calibration_range_indices.append(int(r_idx))
        self.phase_calibration_doppler_bins.append(float(doppler_bin))
        self.phase_calibration_last_target_desc = target_desc
        self.phase_calibration_last_range_idx = int(r_idx)
        self.phase_calibration_last_doppler_bin = float(doppler_bin)
        self._refresh_phase_calibration_button()

        sample_count = len(self.phase_calibration_samples)
        if (
            sample_count == 1
            or sample_count % PHASE_CALIBRATION_PROGRESS_INTERVAL == 0
            or sample_count >= self.phase_calibration_target_samples
        ):
            print(
                "Phase calibration progress: "
                f"{sample_count}/{self.phase_calibration_target_samples} valid samples, "
                f"last {target_desc} at R={r_idx}, D={doppler_bin:+.0f}"
            )

        if sample_count >= self.phase_calibration_target_samples:
            self._finish_phase_calibration()

    def _select_calibration_target(self):
        if not self.phase_ready or self.synced_rd_complex is None:
            return None

        disp_idx = max(0, min(display_channel, len(CHANNELS) - 1))
        synced_rd = self.synced_rd_complex[disp_idx]
        if synced_rd is None or synced_rd.size == 0:
            return None

        ch = self._get_display_channel_runtime()
        latest_disp = ch.current_display_data if ch is not None else {}
        if (
            latest_disp
            and int(latest_disp.get("frame_id", -1)) == int(self.synced_frame_id)
            and latest_disp.get("rd") is not None
        ):
            clusters = self._get_target_clusters(latest_disp)
            if clusters:
                strongest = clusters[0]
                d_idx = int(strongest["peak_doppler_idx"])
                r_idx = int(strongest["peak_range_idx"])
                return d_idx, r_idx, "detector strongest target"

        metric = np.abs(np.asarray(synced_rd))
        if metric.size == 0 or not np.isfinite(metric).any():
            return None
        safe_metric = np.where(np.isfinite(metric), metric, -np.inf)
        peak_flat = int(np.argmax(safe_metric))
        d_idx, r_idx = np.unravel_index(peak_flat, safe_metric.shape)
        return int(d_idx), int(r_idx), "global max target"

    def _select_phase_curve_target(self):
        if not self.phase_ready or self.synced_rd_complex is None:
            return None

        ch = self._get_display_channel_runtime()
        latest_disp = ch.current_display_data if ch is not None else {}
        if not latest_disp:
            return None
        if int(latest_disp.get("frame_id", -1)) != int(self.synced_frame_id):
            return None

        clusters = self._get_target_clusters(latest_disp)
        if not clusters:
            return None

        top_target = clusters[0]
        d_idx = int(top_target["peak_doppler_idx"])
        r_idx = int(top_target["peak_range_idx"])
        return d_idx, r_idx, "clustered top target"

    def calibrate_phase_bias(self):
        if len(CHANNELS) < 2:
            self._set_aoa_status_text("AoA: unavailable (need >=2 channels)")
            print("Calibration skipped: need >=2 channels")
            return

        if self.phase_calibration_active:
            self._cancel_phase_calibration("stopped by user")
            self.update_phase_probe_text()
            return

        self._start_phase_calibration()
        self.update_phase_probe_text()

    def _sync_phase_frame(self):
        self.phase_ready = False
        self.synced_frame_id = None
        self.synced_rd_complex = None

        if len(CHANNELS) < 2:
            return

        with phase_bundle_lock:
            synced_frame_id = latest_phase_bundle_frame_id
            synced_rd_complex = latest_phase_bundle_rd_complex

        if synced_frame_id is None or synced_rd_complex is None:
            return

        if len(synced_rd_complex) < len(CHANNELS):
            return

        rd_complex_list = []
        ref_shape = None
        for ch_id in range(len(CHANNELS)):
            rd_complex = synced_rd_complex[ch_id]
            if rd_complex is None:
                return
            if ref_shape is None:
                ref_shape = rd_complex.shape
            elif rd_complex.shape != ref_shape:
                return
            rd_complex_list.append(rd_complex)

        self.phase_ready = True
        self.synced_frame_id = int(synced_frame_id)
        self.synced_rd_complex = rd_complex_list

    def _compute_phase_vectors(self):
        if (
            not self.phase_ready
            or self.synced_rd_complex is None
            or self.clicked_range_idx is None
            or self.clicked_doppler_idx is None
        ):
            return None
        return self._compute_phase_vectors_at(self.clicked_doppler_idx, self.clicked_range_idx)

    def _compute_phase_vectors_at(self, doppler_idx, range_idx):
        if not self.phase_ready or self.synced_rd_complex is None:
            return None

        rd_ref = self.synced_rd_complex[0]
        if rd_ref is None or rd_ref.size == 0:
            return None

        rows, cols = rd_ref.shape
        d_idx = int(np.clip(doppler_idx, 0, rows - 1))
        r_idx = int(np.clip(range_idx, 0, cols - 1))
        doppler_bin = self.rd_doppler_min + d_idx

        z = np.asarray([rd[d_idx, r_idx] for rd in self.synced_rd_complex], dtype=np.complex64)
        phase_rel = np.angle(z * np.conj(z[0]))
        phase_raw = np.unwrap(phase_rel.astype(np.float64))

        if self.channel_bias_vector.shape[0] != len(CHANNELS):
            self.channel_bias_vector = np.ones(len(CHANNELS), dtype=np.complex128)
            self.phase_calibrated = False

        self.channel_bias_vector = normalize_channel_bias_vector(self.channel_bias_vector, len(CHANNELS))
        safe_bias = np.where(np.abs(self.channel_bias_vector) > 1e-12, self.channel_bias_vector, 1.0 + 0.0j)
        z_comp = z.astype(np.complex128, copy=False) / safe_bias
        phase_comp_rel = np.angle(z_comp * np.conj(z_comp[0]))
        phase_comp = np.unwrap(phase_comp_rel.astype(np.float64))
        phase_comp[0] = 0.0
        return d_idx, r_idx, doppler_bin, phase_raw, phase_comp, z_comp

    def _estimate_bearing(self, snapshot):
        return estimate_bearing(
            snapshot,
            self.center_freq_hz,
            self.antenna_spacing_m,
            self._aoa_method,
            self.fit_peak.isChecked(),
        )

    def _update_phase_curve_plot(self):
        if len(CHANNELS) < 2:
            self.phase_curve_raw_item.setData([], [])
            self.phase_curve_comp_item.setData([], [])
            return
        if self.phase_curve_raw is None:
            self.phase_curve_raw_item.setData([], [])
            self.phase_curve_comp_item.setData([], [])
            self.phase_curve_plot.setYRange(-10.0, 10.0, padding=0.0)
            return

        x = np.arange(1, len(CHANNELS) + 1, dtype=np.float64)
        self.phase_curve_raw_item.setData(x, self.phase_curve_raw)
        if self.phase_calibrated and self.phase_curve_comp is not None:
            self.phase_curve_comp_item.setData(x, self.phase_curve_comp)
        else:
            self.phase_curve_comp_item.setData([], [])
        self.phase_curve_plot.setXRange(0.5, len(CHANNELS) + 0.5, padding=0.0)
        self.phase_curve_plot.setYRange(-10.0, 10.0, padding=0.0)

    def update_top_targets_text(self, ch, latest_disp):
        entries, text, axis_unit, scale_text, range_scale = self._build_top_target_entries(ch, latest_disp)
        if (
            self.md_controls
            and latest_disp
            and latest_disp.get("rd") is not None
            and self.md_controls.panel.channel == display_channel
        ):
            self.md_controls.panel.track_target(
                latest_disp["rd"],
                self._get_target_clusters(latest_disp),
                self.btn_cfar.isChecked(),
                latest_disp["viewer_params"],
                latest_disp["range_fft_size"],
                latest_disp["display_range_downsample"],
                lambda row: self._target_doppler_hz(latest_disp, row),
            )
        self.targets_text.setPlainText(text)
        self._set_spectrum_titles(entries[0] if entries else None, range_scale, axis_unit)
        if entries is None:
            self._update_target_sector_plot(
                [], "bin", self._format_target_sector_scale_text("range bin"), 1.0
            )
            return
        if self._angle_ui_available():
            self._update_target_sector_plot(entries, axis_unit, scale_text, range_scale)

    def set_rd_cutoff(self):
        send_shared_control_command(b"MTFC", round(10 * self.rd_cutoff.value()))
        request_shared_viewer_params()

    def toggle_mti(self):
        global enable_mti
        enable_mti = not enable_mti
        self.update_toggle_style(self.btn_mti, enable_mti)
        send_mti_command(enable_mti)
        if args.backend:
            request_shared_viewer_params()

    def _add_window_selector(self, layout, button):
        row = QtWidgets.QHBoxLayout()
        combo = QtWidgets.QComboBox()
        combo.addItems(["Hamming", "Hann (Hanning)", "Blackman"])
        combo.setCurrentIndex(2 if args.sim_config and not args.backend else 0)
        on_blur(combo, self._apply_windows)
        row.addWidget(button)
        row.addWidget(combo)
        layout.addLayout(row)
        if args.backend:
            button.setEnabled(False)
            combo.setEnabled(False)
            if IS_BI_MODE:
                button.hide()
                combo.hide()
        return combo

    def _apply_windows(self):
        global range_window_kind, doppler_window_kind
        r, d = self.range_window_combo.currentIndex(), self.doppler_window_combo.currentIndex()
        if args.backend:
            send_shared_control_command(
                b"WIND", (r if enable_range_window else 3) | ((d if enable_doppler_window else 3) << 2)
            )
            request_shared_viewer_params()
        else:
            range_window_kind, doppler_window_kind = WINDOWS[r], WINDOWS[d]
            reset_processing_state()

    def _sync_windows(self, flags):
        global enable_range_window, enable_doppler_window
        supported = bool(flags & FLAG_RD_WINDOWS)
        r, d = (flags >> 8) & 3, (flags >> 10) & 3
        enable_range_window, enable_doppler_window = r != 3, d != 3
        for button, combo, index in (
            (self.btn_range_win, self.range_window_combo, r),
            (self.btn_doppler_win, self.doppler_window_combo, d),
        ):
            button.setEnabled(supported)
            combo.setEnabled(supported)
            if index != 3 and not is_editing(combo):
                combo.setCurrentIndex(index)
            self.update_toggle_style(button, index != 3)

    def toggle_range_win(self):
        global enable_range_window
        if not args.backend and local_clean_disables_windows():
            self._enforce_clean_window_policy(announce=True)
            return
        enable_range_window = not enable_range_window
        self.update_toggle_style(self.btn_range_win, enable_range_window)
        self._apply_windows()

    def toggle_doppler_win(self):
        global enable_doppler_window
        if not args.backend and local_clean_disables_windows():
            self._enforce_clean_window_policy(announce=True)
            return
        enable_doppler_window = not enable_doppler_window
        self.update_toggle_style(self.btn_doppler_win, enable_doppler_window)
        self._apply_windows()

    def save_raw(self):
        ch = self._get_display_channel_runtime()
        if ch and "raw" in ch.current_display_data:
            self._save_mat("raw_frame", ch.current_display_data["raw"], "raw")

    def save_rd(self):
        ch = self._get_display_channel_runtime()
        if ch and "rd" in ch.current_display_data:
            self._save_mat("rd_map", ch.current_display_data["rd"], "rd")

    def save_md(self):
        if not IS_BI_MODE:
            if self.md_controls.data is not None:
                self._save_mat("md_map", self.md_controls.data, "md")
            return
        ch = self._get_display_channel_runtime()
        if ch and "md" in ch.current_display_data and ch.current_display_data.get("md") is not None:
            self._save_mat("md_map", ch.current_display_data["md"], "md")

    def _save_mat(self, key, data, suffix):
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"./capture/capture_{suffix}_{ts}.mat"
        try:
            os.makedirs("./capture", exist_ok=True)
            sio.savemat(fname, {key: data})
            print(f"Saved {suffix} to {fname}")
        except Exception as e:
            print(f"Error saving {suffix}: {e}")

    def on_rd_mouse_clicked(self, event):
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return

        ch = self._get_display_channel_runtime()
        if ch is None:
            return

        rd_data = ch.current_display_data.get("rd")
        if rd_data is None or rd_data.size == 0:
            return

        scene_pos = event.scenePos()
        if not self.rd_plot.sceneBoundingRect().contains(scene_pos):
            return

        mouse_point = self.rd_plot.plotItem.vb.mapSceneToView(scene_pos)
        x_val = float(mouse_point.x())
        y_val = float(mouse_point.y())

        rows, cols = rd_data.shape  # rows=doppler bins, cols=range bins
        if self.md_controls and self.md_controls.panel.pick_gate.isChecked():
            if not self.rd_plot.plotItem.vb.sceneBoundingRect().contains(scene_pos) or not (
                self.rd_doppler_min - 0.5 <= x_val < self.rd_doppler_min + rows - 0.5
                and -0.5 <= y_val < cols - 0.5
            ):
                return
            frame = ch.current_display_data
            self.md_controls.panel.pick_delay(
                display_channel,
                int(y_val + 0.5),
                frame["viewer_params"],
                frame["range_fft_size"],
                frame["display_range_downsample"],
            )
        doppler_idx = int(np.clip(round(x_val - self.rd_doppler_min), 0, rows - 1))
        range_idx = int(np.clip(round(y_val), 0, cols - 1))
        doppler_bin = self.rd_doppler_min + doppler_idx

        self.clicked_range_idx = range_idx
        self.clicked_doppler_idx = doppler_idx
        self.rd_click_marker.setData([doppler_bin], [range_idx])

        print(f"Clicked RD point: R={range_idx}, D={doppler_bin:+.0f}")
        self.update_phase_probe_text()

    def update_phase_status(self):
        if len(CHANNELS) < 2:
            if self.phase_calibration_active:
                self._cancel_phase_calibration("need >=2 channels")
            self.phase_ready = False
            self.synced_frame_id = None
            self.synced_rd_complex = None
            self._set_status_label_text(self.lbl_phase_sync, "Phase Sync: unavailable (need >=2 channels)")
            self._set_aoa_status_text("AoA: unavailable (need >=2 channels)")
            return

        frame_tags = ", ".join([f"CH{i + 1}={CHANNELS[i].last_frame_id}" for i in range(len(CHANNELS))])
        if not self.phase_ready or self.synced_frame_id is None or self.synced_rd_complex is None:
            self._set_status_label_text(
                self.lbl_phase_sync,
                f"Phase Sync: waiting synchronized aggregate frame across {len(CHANNELS)} channels ({frame_tags})",
            )
            if self.phase_calibrated:
                self._set_aoa_status_text("AoA: waiting phase sync (calibrated)")
            else:
                self._set_aoa_status_text("AoA: waiting phase sync (not calibrated)")
            return

        self._set_status_label_text(
            self.lbl_phase_sync,
            f"Phase Sync: locked frame {self.synced_frame_id} across {len(CHANNELS)} channels",
        )

    def update_phase_probe_text(self):
        if len(CHANNELS) < 2:
            self.phase_curve_raw = None
            self.phase_curve_comp = None
            self.phase_target_range_idx = None
            self.phase_target_doppler_idx = None
            self._update_phase_curve_plot()
            self._set_status_label_text(
                self.lbl_phase_clicked, "Phase@Clicked: unavailable (need >=2 channels)"
            )
            self._set_aoa_status_text("AoA: unavailable (need >=2 channels)")
            return

        phase_target = self._select_phase_curve_target()
        if phase_target is None:
            self.phase_curve_raw = None
            self.phase_curve_comp = None
            self.phase_target_range_idx = None
            self.phase_target_doppler_idx = None
            self._update_phase_curve_plot()
            self._set_status_label_text(self.lbl_phase_clicked, "Phase@Clicked: click RD map to query")
            if self.phase_calibrated:
                self._set_aoa_status_text("AoA: calibrated; waiting clustered top target")
            else:
                self._set_aoa_status_text("AoA: not calibrated; waiting clustered top target")
            return

        target_d_idx, target_r_idx, target_desc = phase_target
        phase_result = self._compute_phase_vectors_at(target_d_idx, target_r_idx)
        if phase_result is None:
            self.phase_curve_raw = None
            self.phase_curve_comp = None
            self.phase_target_range_idx = None
            self.phase_target_doppler_idx = None
            self._update_phase_curve_plot()
            self._set_status_label_text(
                self.lbl_phase_clicked, "Phase@Clicked: waiting synchronized aggregate frame data"
            )
            if self.phase_calibrated:
                self._set_aoa_status_text("AoA: waiting same-frame phase (calibrated)")
            else:
                self._set_aoa_status_text("AoA: waiting same-frame phase")
            return

        _, r_idx, doppler_bin, phase_raw, phase_comp, z_comp = phase_result
        self.phase_curve_raw = phase_raw
        self.phase_curve_comp = phase_comp
        self.phase_target_range_idx = r_idx
        self.phase_target_doppler_idx = int(target_d_idx)
        self._update_phase_curve_plot()

        aoa_deg, slope = self._estimate_bearing(z_comp)

        calib_tag = "calibrated" if self.phase_calibrated else "uncalibrated"
        clicked_text = "Phase@Clicked: click RD map to query"
        if self.clicked_range_idx is not None and self.clicked_doppler_idx is not None:
            clicked_phase = self._compute_phase_vectors()
            if clicked_phase is not None:
                _, clicked_r_idx, clicked_doppler_bin, clicked_phase_raw, clicked_phase_comp, _ = (
                    clicked_phase
                )
                disp_idx = max(0, min(display_channel, len(CHANNELS) - 1))
                clicked_text = (
                    f"Phase@Clicked R={clicked_r_idx},D={clicked_doppler_bin:+.0f},F={self.synced_frame_id}: "
                    f"CH{disp_idx + 1} raw={float(clicked_phase_raw[disp_idx]):+.3f}, "
                    f"comp={float(clicked_phase_comp[disp_idx]):+.3f} rad"
                )
            else:
                clicked_text = "Phase@Clicked: waiting synchronized aggregate frame data"
        self._set_status_label_text(self.lbl_phase_clicked, clicked_text)

        if aoa_deg is None or slope is None:
            self._set_aoa_status_text(
                f"AoA@Strongest({target_desc}) R={r_idx},D={doppler_bin:+.0f}: estimation unavailable"
            )
            return
        self._set_aoa_status_text(
            f"AoA@Strongest({target_desc}) R={r_idx},D={doppler_bin:+.0f}: {aoa_deg:+.2f} deg, slope={slope:+.4f} rad/ch, "
            f"fc={self.center_freq_hz / 1e9:.3f} GHz ({calib_tag})"
        )

    def _sync_backend_switches(self, flags):
        global cfar_enabled
        if self.btn_cfar.isChecked() != bool(flags & 1):
            cfar_enabled = bool(flags & 1)
            self.btn_cfar.setChecked(cfar_enabled)
            self.refresh_detector_controls(force=True)
        if IS_BI_MODE and self.btn_md.isChecked() != bool(flags & 2):
            self.btn_md.setChecked(bool(flags & 2))
            self.toggle_micro_doppler()

    def _update_stream_status(self, received):
        now = time.monotonic()
        if received:
            if self._last_stream_update is None:
                self._set_status_label_text(self.lbl_status, "Status: Receiving sensing frames")
            self._connecting_since = None
            self._last_stream_update = now
            return
        since = self._last_stream_update if self._last_stream_update is not None else self._connecting_since
        if since is not None and now - since >= 2.0:
            self._last_stream_update = None
            self._connecting_since = None
            self._set_status_label_text(self.lbl_status, "Status: Waiting for backend stream...")

    def update_plots(self):
        global enable_mti
        updated_any = False
        ports = session.ports
        if self._last_ports != ports:
            self._last_ports = ports
            message = "Waiting for backend…"
            if ports:
                message = f"Data {ports.data}"
                if ports.capture:
                    message += f" · Capture base {ports.capture}"
            self.lbl_ports.setText(message)
        if self.md_controls:
            self.md_controls.follow(HOST, display_channel, ports)

        while True:
            try:
                generation = session.startup_sync_queue.get_nowait()
            except Exception:
                break
            if generation != (session.connection_generation, session.backend_session_generation):
                continue
            strd_value = self.txt_strd.text()
            mti_enabled = bool(enable_mti)
            session.launch(send_startup_backend_sync, strd_value, mti_enabled)

        # Apply PARM updates on the Qt thread.
        while True:
            try:
                radio = session.radio_params_queue.get_nowait()
            except Exception:
                break
            if radio.get("stream_mismatch"):
                self._last_stream_update = None
                self._connecting_since = None
                self._set_status_label_text(self.lbl_status, radio["stream_mismatch"])
                continue
            if "rd_mti_cutoff" in radio:
                limits = radio["rd_mti_cutoff"]
                self.rd_cutoff.setEnabled(limits is not None)
                self.rd_cutoff.setSpecialValueText(
                    "Custom SOS" if radio["rd_mti_custom"] else "Auto" if limits else "N/A"
                )
                if limits is None:
                    self.rd_cutoff.setValue(0)
                elif not is_editing(self.rd_cutoff):
                    value, maximum = limits
                    self.rd_cutoff.setMaximum(maximum)
                    self.rd_cutoff.setValue(value)
            if "frontend_params" in radio:
                params = radio["frontend_params"]
                enable_mti = bool(params.flags & FLAG_ENABLE_MTI)
                self.update_toggle_style(self.btn_mti, enable_mti)
                if not self.txt_strd.hasFocus() and not self.txt_strd.isModified():
                    self.txt_strd.setText(str(params.sensing_symbol_stride))
            if "backend_params" in radio:
                params = radio["backend_params"]
                if params != self._last_backend_params:
                    self._last_backend_params = params
                    self._sync_windows(params.flags)
                    try:
                        self.describe_backend_grid(params, session.backend_grid)
                    except ValueError as exc:
                        self.dd_fft_status.setText(f"Native grid in use · {exc}")
                    enable_mti = bool(params.flags & FLAG_ENABLE_MTI)
                    self.update_toggle_style(self.btn_mti, enable_mti)
                    for field, value in (
                        (self.txt_strd, params.sensing_symbol_stride),
                        (self.txt_local_cfar_rank, params.backend_os_rank_percent),
                        (self.txt_local_cfar_suppress_d, params.backend_os_suppress_doppler),
                        (self.txt_local_cfar_suppress_r, params.backend_os_suppress_range),
                    ):
                        if not field.hasFocus() and not field.isModified():
                            field.setText(str(value))
            if "frame_decimation" in radio and not self.spin_frame_decimation.hasFocus():
                self.spin_frame_decimation.setValue(int(radio["frame_decimation"]))
            if "center_freq_hz" in radio:
                self.center_freq_hz = radio["center_freq_hz"]
                if hasattr(self, "txt_center_freq_ghz") and not self.txt_center_freq_ghz.hasFocus():
                    self.txt_center_freq_ghz.setText(f"{self.center_freq_hz / 1e9:.6f}")
                print(f"[PARM] center_freq auto-set to {self.center_freq_hz / 1e9:.6f} GHz")
            if "sample_rate_hz" in radio:
                self.range_scale_sample_rate_hz = radio["sample_rate_hz"]
                self.range_scale_source = "PARM packet"
                print(f"[PARM] sample_rate auto-set to {self.range_scale_sample_rate_hz:.0f} Hz")
            if "antenna_spacing_m" in radio:
                self.antenna_spacing_m = radio["antenna_spacing_m"]
                if hasattr(self, "txt_antenna_spacing_mm") and not self.txt_antenna_spacing_mm.hasFocus():
                    self.txt_antenna_spacing_mm.setText(f"{self.antenna_spacing_m * 1e3:.3f}")
                print(f"[PARM] antenna_spacing auto-set to {self.antenna_spacing_m * 1e3:.3f} mm")

        # Pull latest display item from each channel
        for ch in CHANNELS:
            latest = None
            superseded = 0
            while not ch.display_queue.empty():
                if latest is not None:
                    superseded += 1
                latest = ch.display_queue.get()

            if superseded > 0:
                _warn_drop(
                    f"ui_superseded:{ch.ch_id}",
                    superseded,
                    "UI superseded %d queued CH%d display frames with the latest frame",
                    superseded,
                    ch.ch_id + 1,
                )

            if latest is not None:
                ch.current_display_data = latest
                ch.last_frame_id = latest.get("frame_id", ch.last_frame_id)
                if "dsp_time" in latest:
                    self.total_dsp_time += latest["dsp_time"]
                updated_any = True

        self._update_stream_status(updated_any)

        if len(CHANNELS) != self._last_known_channel_count:
            self._handle_runtime_channel_count_change()
            updated_any = True

        if not updated_any and not self._force_ui_refresh:
            return

        if self._angle_ui_available():
            self._sync_phase_frame()
            self._collect_phase_calibration_sample()
            # Update phase status text only (no heavy compute in UI thread).
            self.update_phase_status()
        else:
            self.phase_ready = False
            self.synced_frame_id = None
            self.synced_rd_complex = None
        self.refresh_detector_controls()

        # Update currently displayed channel
        ch = self._get_display_channel_runtime()
        if ch is None:
            self._set_status_label_text(self.lbl_sender, "Sender: N/A")
            self._set_status_label_text(self.lbl_params, "Params: N/A")
            if IS_BI_MODE:
                self._set_status_label_text(self.lbl_buffer, "MD Buffer: N/A")
            self._set_status_label_text(self.lbl_cfar, "Detector: N/A")
            self.rd_click_marker.setData([], [])
            self.rd_cfar_marker.setData([], [])
            self._last_rendered_display_key = None
            self._last_top_targets_key = None
            self.update_top_targets_text(None, None)
        else:
            latest_disp = ch.current_display_data
            rd_data = latest_disp.get("rd")
            md_data = latest_disp.get("md") if IS_BI_MODE else None
            if rd_data is not None:
                axes_key = (
                    latest_disp["viewer_params"],
                    latest_disp["range_fft_size"],
                    latest_disp["doppler_fft_size"],
                    latest_disp["source_doppler_rows"],
                    latest_disp["display_doppler_bins"],
                    rd_data.shape,
                    latest_disp["display_downsample"],
                    latest_disp["display_range_downsample"],
                    self.velocity_carrier_hz,
                )
            if rd_data is not None and axes_key != getattr(self, "_display_axes", None):
                self._display_axes = axes_key
                self.physical_plot_axes.update(
                    self.rd_plot,
                    self.md_plot,
                    latest_disp["viewer_params"],
                    range_fft_size=latest_disp["range_fft_size"],
                    doppler_fft_size=latest_disp["doppler_fft_size"],
                    source_rows=latest_disp["source_doppler_rows"],
                    display_bins=latest_disp["display_doppler_bins"],
                    displayed_rows=rd_data.shape[0],
                    downsample=latest_disp["display_downsample"],
                    range_downsample=latest_disp["display_range_downsample"],
                    velocity_carrier_hz=self.velocity_carrier_hz if not IS_BI_MODE else None,
                    independent_md=not IS_BI_MODE,
                )
            if md_data is not None:
                self.md_fft_status.setText(f"Active FFT {md_data.shape[0]} · window 256 · hop 64")
            if args.backend:
                if self._fit_pending:
                    self.fit_spectrum_levels(initial=True)
                flags = latest_disp.get("cfar_stats", {}).get("backend_flags")
                if flags is not None:
                    self._sync_backend_switches(flags)
            if args.backend and self._overlay_index != 0:
                overlay_points = latest_disp.get("cfar_points") if self._overlay_index == 1 else None
            else:
                overlay_points = self._get_overlay_cluster_points(latest_disp)
            frame_id = int(latest_disp.get("frame_id", -1))
            display_render_key = (display_channel, frame_id)
            redraw_display = display_render_key != self._last_rendered_display_key
            top_targets_key = (
                display_channel,
                frame_id,
                int(self.synced_frame_id) if self.synced_frame_id is not None else -1,
                int(bool(self.phase_calibrated)),
                int(round(self.center_freq_hz)),
                self.velocity_carrier_hz,
                int(self.target_sector_min_range_bin),
                int(self.target_sector_max_range_bins),
                int(cfar_os_suppress_doppler),
                int(cfar_os_suppress_range),
                int(get_dbscan_eps_doppler()),
                int(get_dbscan_eps_range()),
                int(target_dbscan_min_samples),
                str(local_detector_mode),
                str(delay_estimator_mode),
                float(superres_peak_rel_threshold_db),
            )
            refresh_targets = top_targets_key != self._last_top_targets_key

            if rd_data is not None and redraw_display:
                self.rd_img.setImage(rd_data, autoLevels=False)
                rd_levels = latest_disp.get("rd_levels")
                if isinstance(rd_levels, (tuple, list)) and len(rd_levels) == 2:
                    low_level = float(rd_levels[0])
                    high_level = float(rd_levels[1])
                else:
                    low_level, high_level = get_delay_doppler_display_db_range()
                levels = (low_level, high_level)
                if levels != getattr(self, "_rd_levels", None):
                    self._rd_levels = levels
                    self.rd_img.setLevels(levels)
                    self.rd_colorbar.setLevels(values=levels)
                rows, cols = rd_data.shape  # rows=doppler, cols=range
                self.rd_doppler_min = -float(rows // 2) if args.backend else -0.5 * float(rows)
                self.rd_doppler_span = float(rows)
                self.rd_img.setRect(
                    QtCore.QRectF(self.rd_doppler_min - 0.5, -0.5, self.rd_doppler_span, float(cols))
                )
                if overlay_points is not None and len(overlay_points) > 0:
                    x_pts = self.rd_doppler_min + overlay_points[:, 0].astype(np.float32)
                    y_pts = overlay_points[:, 1].astype(np.float32)
                    self.rd_cfar_marker.setData(x_pts, y_pts)
                else:
                    self.rd_cfar_marker.setData([], [])
                if self.clicked_range_idx is not None and self.clicked_doppler_idx is not None:
                    d_idx = int(np.clip(self.clicked_doppler_idx, 0, rows - 1))
                    r_idx = int(np.clip(self.clicked_range_idx, 0, cols - 1))
                    doppler_bin = self.rd_doppler_min + d_idx
                    self.rd_click_marker.setData([doppler_bin], [r_idx])
                self._last_rendered_display_key = display_render_key
            if md_data is not None and redraw_display:
                self.md_img.setImage(md_data, autoLevels=False)
                md_low_level, md_high_level = get_micro_doppler_display_db_range()
                self.md_img.setLevels((md_low_level, md_high_level))
                self.md_colorbar.setLevels(values=(md_low_level, md_high_level))
                md_extent = latest_disp.get("md_extent")
                if md_extent is not None and len(md_extent) == 4:
                    self.md_img.setRect(QtCore.QRectF(*image_bounds_from_centers(md_extent, *md_data.shape)))

            with ch.sender_lock:
                if ch.sender_ip:
                    self._set_status_label_text(
                        self.lbl_sender,
                        f"Sender(CH{ch.ch_id + 1}): {ch.sender_ip}:{ch.control_port} | Frame: {ch.last_frame_id}",
                    )
                else:
                    self._set_status_label_text(self.lbl_sender, f"Sender(CH{ch.ch_id + 1}): Detecting...")

            params = get_viewer_params(ch)
            params_text = (
                f"Params(CH{ch.ch_id + 1}): {params.describe()} | "
                f"local_fft={get_processing_range_fft_size()}x{get_processing_doppler_fft_size()} | "
                f"view={get_display_range_bin_limit()}x{get_display_doppler_bin_limit()} | "
                f"delay_est={get_delay_estimator_label()} thr={superres_peak_rel_threshold_db:.1f}dB"
            )
            if args.backend:
                params_text = f"CH{ch.ch_id + 1} · {params.describe()} · view {get_display_range_bin_limit()} × {get_display_doppler_bin_limit()}"
            if ch.last_param_error:
                params_text += f" | last_error={ch.last_param_error}"
            self._set_status_label_text(self.lbl_params, params_text)

            if IS_BI_MODE:
                with ch.micro_lock:
                    self._set_status_label_text(
                        self.lbl_buffer,
                        f"MD Buffer(CH{ch.ch_id + 1}): {len(ch.micro_doppler_buffer)}/{BUFFER_LENGTH}",
                    )
                if args.backend:
                    self._set_status_label_text(
                        self.lbl_buffer,
                        "Backend MD · waiting"
                        if md_data is None
                        else f"Backend MD · {md_data.shape[0]} × {md_data.shape[1]}",
                    )
                    if md_data is None:
                        self.md_img.clear()
            detector_mode = latest_disp.get("detector_mode", "local_clean")
            detector_summary = latest_disp.get("detector_summary") or {}
            cfar_stats = latest_disp.get("cfar_stats") or {}
            if str(detector_mode).startswith("delay_superres_"):
                mode_label = str(detector_summary.get("mode", get_delay_estimator_label()))
                rows_processed = int(detector_summary.get("rows_processed", 0))
                rows_total = int(detector_summary.get("rows_total", 0))
                rows_detected = int(detector_summary.get("rows_detected", 0))
                source_count_max = int(detector_summary.get("source_count_max", 0))
                threshold_db = float(detector_summary.get("threshold_db", superres_peak_rel_threshold_db))
                compute_backend = str(detector_summary.get("compute_backend", "cpu"))
                cpu_rows_fetched = int(detector_summary.get("cpu_rows_fetched", 0))
                rows_capped = int(detector_summary.get("rows_capped", 0))
                hit_count = 0 if overlay_points is None else int(len(overlay_points))
                cfar_status = (
                    f"Detector(CH{ch.ch_id + 1}): {mode_label} hits={hit_count} "
                    f"rows={rows_processed}/{rows_total} rows_detected={rows_detected} "
                    f"kmax={source_count_max} thr={threshold_db:.1f}dB "
                    f"subc={int(detector_summary.get('subcarrier_count', 0))} "
                    f"capped={rows_capped} "
                    f"cpu_rows={cpu_rows_fetched} "
                    f"backend={compute_backend}"
                )
                cfar_status_short = (
                    f"Detector(CH{ch.ch_id + 1}): {mode_label} "
                    f"h={hit_count} r={rows_processed}/{rows_total} "
                    f"k={source_count_max} t={threshold_db:.1f} "
                    f"cap={rows_capped} "
                    f"cpu={cpu_rows_fetched} {compute_backend}"
                )
            elif detector_mode == "backend_os_cfar":
                cfar_status_short = (
                    f"Backend OS-CFAR · {latest_disp['cfar_hits']} hits · {latest_disp['cfar_shown_hits']} in view"
                    if cfar_enabled
                    else "Backend OS-CFAR off"
                )
                cfar_status = f"{cfar_status_short} · rank {params.backend_os_rank_percent:g}% · suppression {params.backend_os_suppress_doppler}/{params.backend_os_suppress_range} · invalid {cfar_stats.get('invalid_cells', 0)}"
            elif detector_mode == "local_os_cfar":
                cfar_status = f"Detector(CH{ch.ch_id + 1}): OS-CFAR {'on' if cfar_enabled else 'off'}"
                if cfar_enabled:
                    cfar_status += (
                        f" raw={int(latest_disp.get('cfar_hits', 0))}"
                        f" shown={int(latest_disp.get('cfar_shown_hits', 0))}"
                        f" pmin={cfar_stats.get('power_min_db', cfar_min_power_db):.1f}dB"
                        f" rank={int(cfar_stats.get('os_rank_index', 0)) + 1}/{int(cfar_stats.get('training_cells', 0))}"
                        f" pct={cfar_stats.get('rank_percent', cfar_os_rank_percent):.0f}%"
                        f" supp=({int(cfar_stats.get('suppress_d', cfar_os_suppress_doppler))},{int(cfar_stats.get('suppress_r', cfar_os_suppress_range))})"
                        f" dbscan=({get_dbscan_eps_doppler()},{get_dbscan_eps_range()},{target_dbscan_min_samples})"
                        f" invalid={int(cfar_stats.get('invalid_cells', 0))}"
                        f" noise=[{cfar_stats.get('noise_min', 0.0):.2e},{cfar_stats.get('noise_max', 0.0):.2e}]"
                    )
                cfar_status_short = f"Detector(CH{ch.ch_id + 1}): OS-CFAR {'on' if cfar_enabled else 'off'}"
                if cfar_enabled:
                    cfar_status_short += (
                        f" raw={int(latest_disp.get('cfar_hits', 0))}"
                        f" sh={int(latest_disp.get('cfar_shown_hits', 0))}"
                        f" k={int(cfar_stats.get('os_rank_index', 0)) + 1}"
                        f" s={int(cfar_stats.get('suppress_d', cfar_os_suppress_doppler))}/{int(cfar_stats.get('suppress_r', cfar_os_suppress_range))}"
                        f" db={get_dbscan_eps_doppler()}/{get_dbscan_eps_range()}/{target_dbscan_min_samples}"
                    )
            else:
                cfar_status = f"Detector(CH{ch.ch_id + 1}): CLEAN {'on' if cfar_enabled else 'off'}"
                if cfar_enabled:
                    cfar_status += (
                        f" raw={int(latest_disp.get('cfar_hits', 0))}"
                        f" shown={int(latest_disp.get('cfar_shown_hits', 0))}"
                        f" pmin={cfar_stats.get('power_min_db', clean_min_power_db):.1f}dB"
                        f" gain={cfar_stats.get('loop_gain', clean_loop_gain):.2f}"
                        f" dbscan=({get_dbscan_eps_doppler()},{get_dbscan_eps_range()},{target_dbscan_min_samples})"
                        f" psf={int(cfar_stats.get('psf_rows', 0))}x{int(cfar_stats.get('psf_cols', 0))}"
                        f" stop={cfar_stats.get('stop_reason', 'n/a')}"
                        f" resid={cfar_stats.get('residual_peak_db', 0.0):.1f}dB"
                    )
                cfar_status_short = f"Detector(CH{ch.ch_id + 1}): CLEAN {'on' if cfar_enabled else 'off'}"
                if cfar_enabled:
                    cfar_status_short += (
                        f" raw={int(latest_disp.get('cfar_hits', 0))}"
                        f" sh={int(latest_disp.get('cfar_shown_hits', 0))}"
                        f" p={cfar_stats.get('power_min_db', clean_min_power_db):.0f}"
                        f" g={cfar_stats.get('loop_gain', clean_loop_gain):.2f}"
                        f" db={get_dbscan_eps_doppler()}/{get_dbscan_eps_range()}/{target_dbscan_min_samples}"
                    )
            self._set_status_label_text(self.lbl_cfar, cfar_status_short)
            self.lbl_cfar.setToolTip(cfar_status)
            if refresh_targets:
                self.update_top_targets_text(ch, latest_disp)
                self._last_top_targets_key = top_targets_key

        self._force_ui_refresh = False

        if self._angle_ui_available():
            self.update_phase_probe_text()
        self.refresh_display_button_text()

        # Queue status
        queue_states = " ".join(
            [f"CH{i + 1}:disp={CHANNELS[i].display_queue.qsize()}" for i in range(len(CHANNELS))]
        )
        self._set_status_label_text(
            self.lbl_queue, f"Q(agg/disp) AGG:{session.aggregate_frame_queue.qsize()} {queue_states}"
        )

        # FPS + DSP time
        if updated_any:
            self.frame_count += 1

        current_time = time.time()
        elapsed = current_time - self.last_update_time
        if elapsed > 0.5:
            fps = self.frame_count / elapsed
            avg_dsp = (self.total_dsp_time / self.frame_count * 1000) if self.frame_count > 0 else 0.0
            self._set_status_label_text(self.lbl_fps, f"FPS: {fps:.1f} | DSP: {avg_dsp:.1f}ms")
            self.frame_count = 0
            self.total_dsp_time = 0.0
            self.last_update_time = current_time

    def closeEvent(self, event):
        if self.md_controls:
            self.md_controls.panel.disconnect_capture()
        session.running = False
        self._settings.save_now()
        self.targets_window.close()
        print("Closing application...")
        event.accept()


def run_app(argv=None):
    active = configure_session(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    apply_viewer_theme(app)
    window = None
    try:
        active.start(control_receiver, data_receiver, dsp_worker)
        window = MainWindow()
        window.show()
        return app.exec()
    finally:
        active.close()
        if window is not None:
            # Destroy the two top-level windows while QApplication is still alive.
            for widget in (window.targets_window, window):
                widget.deleteLater()
                QtCore.QCoreApplication.sendPostedEvents(widget, QtCore.QEvent.Type.DeferredDelete)


if __name__ == "__main__":
    sys.exit(run_app())
