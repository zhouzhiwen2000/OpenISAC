"""Robust channel phase calibration shared by both sensing viewers."""

from __future__ import annotations

import numpy as np

PHASE_CALIBRATION_MAD_SCALE = 3.5
PHASE_CALIBRATION_MIN_ERROR = 0.05
PHASE_CALIBRATION_MIN_INLIERS = 80


def normalize_channel_bias_vector(bias_vector: np.ndarray, channels: int) -> np.ndarray:
    vec = np.asarray(bias_vector, dtype=np.complex128)
    if vec.ndim != 1 or vec.shape[0] != channels:
        return np.ones(channels, dtype=np.complex128)
    if not np.all(np.isfinite(vec.real)) or not np.all(np.isfinite(vec.imag)):
        return np.ones(channels, dtype=np.complex128)
    ref = vec[0]
    if np.abs(ref) <= 1e-12:
        return np.ones(channels, dtype=np.complex128)
    vec = vec / ref
    vec[0] = 1.0 + 0.0j
    return vec


def estimate_phase_bias_from_samples(samples: np.ndarray, channels: int):
    if samples is None or samples.ndim != 2 or samples.shape[0] == 0:
        return None, None, None
    samples = samples.astype(np.complex128, copy=False)
    compare = samples[:, 1:] if samples.shape[1] > 1 else samples
    if compare.shape[1] == 0:
        return None, None, None
    safe_compare = np.where(np.abs(compare) > 1e-12, compare, 1.0 + 0.0j)
    if samples.shape[0] == 1:
        center = samples[0]
    else:
        pairwise_ratio = compare[:, None, :] / safe_compare[None, :, :]
        pairwise_error = np.mean(np.square(np.abs(pairwise_ratio - 1.0)), axis=2)
        center_idx = int(np.argmin(np.median(pairwise_error, axis=1)))
        center = samples[center_idx]
    center_compare = center[1:] if center.shape[0] > 1 else center
    safe_center_compare = np.where(np.abs(center_compare) > 1e-12, center_compare, 1.0 + 0.0j)
    sample_ratio = compare / safe_center_compare[None, :]
    sample_error = np.sqrt(np.mean(np.square(np.abs(sample_ratio - 1.0)), axis=1))
    median_error = float(np.median(sample_error))
    mad_error = float(np.median(np.abs(sample_error - median_error)))
    robust_sigma = max(1.4826 * mad_error, PHASE_CALIBRATION_MIN_ERROR)
    threshold = median_error + PHASE_CALIBRATION_MAD_SCALE * robust_sigma
    inlier_mask = sample_error <= threshold
    min_inliers = max(PHASE_CALIBRATION_MIN_INLIERS, samples.shape[0] // 3)
    if int(np.count_nonzero(inlier_mask)) < min_inliers:
        return None, inlier_mask, threshold
    mean_vector = np.mean(samples[inlier_mask], axis=0)
    if not np.all(np.isfinite(mean_vector.real)) or not np.all(np.isfinite(mean_vector.imag)):
        return None, inlier_mask, threshold
    if np.abs(mean_vector[0]) <= 1e-12:
        return None, inlier_mask, threshold
    bias = normalize_channel_bias_vector(mean_vector, channels)
    return bias, inlier_mask, threshold
