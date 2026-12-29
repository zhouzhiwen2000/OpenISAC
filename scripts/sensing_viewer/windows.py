"""Symmetric FFT windows in the WIND command's wire order."""

import numpy as np

WINDOWS = ("hamming", "hann", "blackman", "rectangular")


def symmetric_window(length, kind):
    if length < 3 and kind != "hamming":
        return np.ones(length)
    return {
        "hamming": np.hamming,
        "hann": np.hanning,
        "hanning": np.hanning,
        "blackman": np.blackman,
        "rectangular": np.ones,
    }[kind](length)
