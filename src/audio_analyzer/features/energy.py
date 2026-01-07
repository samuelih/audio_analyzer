"""Energy and dynamics feature extraction."""

from dataclasses import dataclass
from typing import Tuple

import librosa
import numpy as np


@dataclass
class EnergyFeatures:
    """Energy and dynamics characteristics of audio."""

    rms_mean: float  # Mean RMS energy
    rms_std: float  # RMS standard deviation
    rms_max: float  # Peak RMS
    rms_curve: np.ndarray  # RMS over time
    rms_times: np.ndarray  # Time points for RMS curve
    dynamic_range: float  # Difference between loud and quiet (dB)
    peak_to_average: float  # Crest factor
    loudness_range: float  # Variation in loudness


def extract_energy(
    y: np.ndarray,
    sr: int,
    hop_length: int = 512,
    smooth_seconds: float = 1.0,
) -> EnergyFeatures:
    """
    Extract energy features from audio signal.

    Args:
        y: Audio signal
        sr: Sample rate
        hop_length: Hop length for frame analysis
        smooth_seconds: Smoothing window in seconds

    Returns:
        EnergyFeatures dataclass
    """
    # Compute RMS energy
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]

    # Time axis for RMS
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    # Smooth RMS for cleaner envelope
    smooth_frames = int(smooth_seconds * sr / hop_length)
    if smooth_frames > 1 and smooth_frames < len(rms):
        kernel = np.ones(smooth_frames) / smooth_frames
        rms_smooth = np.convolve(rms, kernel, mode="same")
    else:
        rms_smooth = rms

    # Dynamic range (in dB)
    rms_db = librosa.amplitude_to_db(rms + 1e-10)
    # Use 10th and 90th percentile to avoid outliers
    low_db = np.percentile(rms_db, 10)
    high_db = np.percentile(rms_db, 90)
    dynamic_range = high_db - low_db

    # Peak to average ratio (crest factor)
    if np.mean(rms) > 0:
        peak_to_average = float(np.max(rms) / np.mean(rms))
    else:
        peak_to_average = 1.0

    # Loudness range (variation in loudness)
    loudness_range = float(np.std(rms_db))

    return EnergyFeatures(
        rms_mean=float(np.mean(rms)),
        rms_std=float(np.std(rms)),
        rms_max=float(np.max(rms)),
        rms_curve=rms_smooth,
        rms_times=rms_times,
        dynamic_range=float(dynamic_range),
        peak_to_average=peak_to_average,
        loudness_range=loudness_range,
    )


def get_energy_envelope(
    y: np.ndarray,
    sr: int,
    hop_length: int = 512,
    smooth_seconds: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get smoothed energy envelope for structure analysis.

    Args:
        y: Audio signal
        sr: Sample rate
        hop_length: Hop length
        smooth_seconds: Smoothing window

    Returns:
        Tuple of (times, smoothed_rms)
    """
    features = extract_energy(y, sr, hop_length, smooth_seconds)
    return features.rms_times, features.rms_curve


def normalize_energy_curve(rms: np.ndarray) -> np.ndarray:
    """
    Normalize energy curve to 0-1 range.

    Args:
        rms: RMS energy array

    Returns:
        Normalized energy array
    """
    if np.max(rms) > 0:
        return (rms - np.min(rms)) / (np.max(rms) - np.min(rms))
    return rms


def compute_energy_delta(
    rms: np.ndarray,
    times: np.ndarray,
    window_seconds: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute energy change rate for drop/build detection.

    Args:
        rms: RMS energy curve
        times: Time points
        window_seconds: Window for derivative computation

    Returns:
        Tuple of (times, energy_delta)
    """
    if len(times) < 2:
        return times, np.zeros_like(rms)

    dt = times[1] - times[0]
    window_frames = max(1, int(window_seconds / dt))

    # Compute smoothed derivative
    delta = np.zeros_like(rms)
    for i in range(window_frames, len(rms)):
        delta[i] = (rms[i] - rms[i - window_frames]) / window_seconds

    return times, delta


def find_energy_peaks(
    rms: np.ndarray,
    times: np.ndarray,
    threshold_percentile: float = 75,
    min_distance_seconds: float = 8.0,
) -> list[float]:
    """
    Find high-energy peaks in the track.

    Args:
        rms: RMS energy curve
        times: Time points
        threshold_percentile: Minimum percentile for peak detection
        min_distance_seconds: Minimum time between peaks

    Returns:
        List of peak times in seconds
    """
    if len(rms) < 2:
        return []

    # Threshold
    threshold = np.percentile(rms, threshold_percentile)

    # Find local maxima
    dt = times[1] - times[0] if len(times) > 1 else 1.0
    min_distance_frames = int(min_distance_seconds / dt)

    peaks = []
    for i in range(1, len(rms) - 1):
        if rms[i] > threshold:
            # Check if local maximum
            if rms[i] > rms[i - 1] and rms[i] > rms[i + 1]:
                # Check distance from previous peak
                if not peaks or (i - peaks[-1]) >= min_distance_frames:
                    peaks.append(i)

    return [float(times[p]) for p in peaks]
