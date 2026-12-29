from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import sys

import numpy as np

USE_NVIDIA_GPU = False
USE_APPLE_GPU = False
USE_INTEL_GPU = False
cp = None
xp = np
mx = None
BACKEND_NAME = "CPU"
FORCED_BACKEND = os.environ.get("OPENISAC_BACKEND", "auto").strip().lower()

if FORCED_BACKEND not in {"auto", "cpu", "cuda", "apple", "mlx", "intel"}:
    print(f"Backend: Unknown OPENISAC_BACKEND={FORCED_BACKEND!r}; falling back to auto")
    FORCED_BACKEND = "auto"


def _backend_allowed(name: str) -> bool:
    if name == "mlx":
        return FORCED_BACKEND in ("auto", "apple", "mlx")
    return FORCED_BACKEND in ("auto", name)


def _probe_mlx_backend(timeout_s: float = 5.0) -> tuple[bool, str]:
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        return False, "MLX backend requires Apple Silicon macOS"

    probe_code = (
        "import mlx.core as mx\n"
        "x = mx.array([1.0], dtype=mx.float32)\n"
        "y = mx.fft.fftshift(mx.array([[1+0j, 2+0j]], dtype=mx.complex64), axes=(1,))\n"
        "z = mx.fft.ifft(y, axis=1)\n"
        "_ = float(mx.abs(z).sum().item())\n"
        "print('mlx-ok')\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", probe_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            env=dict(os.environ, PYTHONNOUSERSITE="1"),
        )
    except Exception as exc:
        return False, f"MLX probe failed: {exc}"

    if result.returncode == 0 and "mlx-ok" in result.stdout:
        return True, "Apple GPU via MLX"

    stderr = (result.stderr or "").strip().splitlines()
    detail = stderr[-1] if stderr else f"probe exited with code {result.returncode}"
    return False, f"MLX probe failed: {detail}"


_INTEL_PROBE_MARKER = "OPENISAC_INTEL_PROBE="


def _probe_intel_backend(timeout_s: float = 5.0) -> tuple[bool, str]:
    """Probe dpctl/dpnp in a child process so native failures stay isolated."""
    probe_code = (
        "import json\n"
        "try:\n"
        "    import dpctl\n"
        "    import dpnp\n"
        "except ImportError as exc:\n"
        "    payload = {'status': 'unavailable', 'detail': str(exc)}\n"
        "else:\n"
        "    try:\n"
        "        devices = [device for device in dpctl.get_devices() if device.is_gpu]\n"
        "        if devices:\n"
        "            payload = {'status': 'ok', 'device': devices[0].name}\n"
        "        else:\n"
        "            payload = {'status': 'no-gpu'}\n"
        "    except Exception as exc:\n"
        "        payload = {\n"
        "            'status': 'error',\n"
        "            'detail': f'{type(exc).__name__}: {exc}',\n"
        "        }\n"
        f"print({_INTEL_PROBE_MARKER!r} + json.dumps(payload))\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", probe_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            env=dict(os.environ, PYTHONNOUSERSITE="1"),
        )
    except subprocess.TimeoutExpired:
        return False, f"Intel GPU probe timed out after {timeout_s:g}s"
    except Exception as exc:
        return False, f"Intel GPU probe failed to start: {exc}"

    if result.returncode < 0:
        signal_number = -result.returncode
        try:
            signal_name = signal.Signals(signal_number).name
        except ValueError:
            signal_name = "unknown signal"
        return False, (f"Intel GPU probe process terminated by {signal_name} ({signal_number})")

    if result.returncode != 0:
        stderr = (result.stderr or "").strip().splitlines()
        detail = stderr[-1] if stderr else f"exit code {result.returncode}"
        return False, f"Intel GPU probe failed: {detail}"

    payload_line = next(
        (
            line[len(_INTEL_PROBE_MARKER) :]
            for line in reversed((result.stdout or "").splitlines())
            if line.startswith(_INTEL_PROBE_MARKER)
        ),
        None,
    )
    if payload_line is None:
        return False, "Intel GPU probe returned no result"

    try:
        payload = json.loads(payload_line)
    except (TypeError, json.JSONDecodeError) as exc:
        return False, f"Intel GPU probe returned an invalid result: {exc}"

    status = payload.get("status")
    if status == "ok" and payload.get("device"):
        return True, str(payload["device"])
    if status == "unavailable":
        detail = payload.get("detail", "dpctl/dpnp is not installed")
        return False, f"Intel GPU backend unavailable: {detail}"
    if status == "no-gpu":
        return False, "No Intel GPU device was detected"
    if status == "error":
        detail = payload.get("detail", "unknown error")
        return False, f"Intel GPU probe failed: {detail}"
    return False, f"Intel GPU probe returned unknown status: {status!r}"


if _backend_allowed("cuda"):
    try:
        import cupy as _cp

        try:
            _gpu_count = _cp.cuda.runtime.getDeviceCount()
            if _gpu_count > 0:
                USE_NVIDIA_GPU = True
                cp = _cp
                xp = _cp
                BACKEND_NAME = f"NVIDIA GPU via CuPy (devices: {_gpu_count})"
                print(f"Backend: Using {BACKEND_NAME}")
        except Exception as _e:
            print(f"Backend: CuPy available but CUDA init failed: {_e}")
    except ImportError:
        if FORCED_BACKEND == "cuda":
            print("Backend: Forced CUDA backend requested but CuPy is not installed")

if not USE_NVIDIA_GPU and _backend_allowed("mlx"):
    _mlx_ok, _mlx_msg = _probe_mlx_backend()
    if _mlx_ok:
        import mlx.core as _mx

        if not hasattr(_mx, "fft") or not hasattr(_mx.fft, "fftshift"):
            _mlx_msg = "MLX import succeeded but required FFT APIs are missing"
        else:
            USE_APPLE_GPU = True
            mx = _mx
            BACKEND_NAME = _mlx_msg
            print(f"Backend: Using {BACKEND_NAME}")

    if not USE_APPLE_GPU and FORCED_BACKEND in {"apple", "mlx"}:
        print(f"Backend: Forced MLX backend unavailable: {_mlx_msg}")

if not USE_NVIDIA_GPU and not USE_APPLE_GPU and _backend_allowed("intel"):
    _intel_ok, _intel_msg = _probe_intel_backend()
    if _intel_ok:
        try:
            import dpnp as _dpnp
        except Exception as exc:
            _intel_msg = f"Intel GPU probe passed but dpnp import failed: {exc}"
        else:
            USE_INTEL_GPU = True
            cp = _dpnp
            xp = _dpnp
            BACKEND_NAME = f"Intel GPU via dpnp ({_intel_msg})"
            print(f"Backend: Using {BACKEND_NAME}")

    if not USE_INTEL_GPU and (
        FORCED_BACKEND == "intel" or "terminated by" in _intel_msg or "timed out" in _intel_msg
    ):
        print(f"Backend: {_intel_msg}; using CPU")

USE_GPU = USE_NVIDIA_GPU or USE_APPLE_GPU or USE_INTEL_GPU
if not USE_GPU:
    print("Backend: No GPU acceleration available; using CPU")

HAVE_NUMBA = False
njit = None
prange = range
try:
    from numba import njit as _njit
    from numba import prange as _prange

    HAVE_NUMBA = True
    njit = _njit
    prange = _prange
    print("Backend: Numba available for CPU acceleration")
except ImportError:
    print("Backend: Numba not available")


def to_numpy(arr):
    if hasattr(arr, "get"):
        return arr.get()
    if hasattr(arr, "asnumpy"):
        return arr.asnumpy()
    if hasattr(arr, "__array__"):
        return np.asarray(arr)
    return arr


def to_cpu_array(arr, dtype=None):
    host = to_numpy(arr)
    if dtype is None:
        return np.asarray(host)
    return np.asarray(host, dtype=dtype)


try:
    from scipy.signal import stft
except Exception:

    def stft(x, fs=1.0, window="hamming", nperseg=256, noverlap=192, nfft=256, return_onesided=False):
        x = np.asarray(x)
        if x.ndim != 1:
            x = x.ravel()
        step = nperseg - noverlap
        if isinstance(window, str):
            w = (
                np.hamming(nperseg).astype(np.float32)
                if window.lower() == "hamming"
                else np.ones(nperseg, dtype=np.float32)
            )
        else:
            w = np.asarray(window).astype(np.float32)
        n_frames = 1 + max(0, (len(x) - nperseg) // step)
        Zxx = np.empty((nfft, n_frames), dtype=np.complex64)
        for i in range(n_frames):
            start = i * step
            seg = x[start : start + nperseg]
            if len(seg) < nperseg:
                seg = np.pad(seg, (0, nperseg - len(seg)))
            buf = np.zeros(nfft, dtype=np.complex64)
            buf[:nperseg] = (seg * w).astype(np.complex64)
            Zxx[:, i] = np.fft.fft(buf)
        f = np.fft.fftfreq(nfft, d=1.0 / fs)
        t = (np.arange(n_frames) * step) / fs
        return f, t, Zxx
