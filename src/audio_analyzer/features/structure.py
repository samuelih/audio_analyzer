"""Track structure detection (drops, breakdowns, builds)."""

from dataclasses import dataclass
from typing import List, Tuple, Optional

import librosa
import numpy as np
from scipy import signal as scipy_signal
from scipy.ndimage import uniform_filter1d


@dataclass
class StructureFeatures:
    """Track structure analysis."""

    drops: List[float]  # Drop timestamps in seconds
    breakdowns: List[Tuple[float, float]]  # (start, end) pairs
    builds: List[Tuple[float, float]]  # Build-up sections
    intro_end: Optional[float]  # End of intro
    outro_start: Optional[float]  # Start of outro
    segment_boundaries: List[float]  # All detected segment boundaries


def extract_structure(
    y: np.ndarray,
    sr: int,
    hop_length: int = 512,
    energy_features=None,  # Optional EnergyFeatures
) -> StructureFeatures:
    """
    Extract structural features from audio.

    Args:
        y: Audio signal
        sr: Sample rate
        hop_length: Hop length
        energy_features: Pre-computed energy features (optional)

    Returns:
        StructureFeatures dataclass
    """
    # Compute RMS energy curve
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    # Smooth energy curve
    smooth_frames = int(1.0 * sr / hop_length)
    if smooth_frames > 1:
        rms_smooth = uniform_filter1d(rms, size=smooth_frames)
    else:
        rms_smooth = rms

    # Normalize
    rms_norm = (rms_smooth - np.min(rms_smooth)) / (np.max(rms_smooth) - np.min(rms_smooth) + 1e-10)

    # Detect segment boundaries using novelty
    boundaries = detect_segment_boundaries(y, sr, hop_length)

    # Detect drops
    drops = detect_drops(rms_norm, times, boundaries)

    # Detect breakdowns (low energy sections)
    breakdowns = detect_breakdowns(rms_norm, times)

    # Detect build sections (energy ramps before drops)
    builds = detect_builds(rms_norm, times, drops)

    # Detect intro/outro
    duration = len(y) / sr
    intro_end = detect_intro_end(rms_norm, times, duration)
    outro_start = detect_outro_start(rms_norm, times, duration)

    return StructureFeatures(
        drops=drops,
        breakdowns=breakdowns,
        builds=builds,
        intro_end=intro_end,
        outro_start=outro_start,
        segment_boundaries=boundaries,
    )


def detect_segment_boundaries(
    y: np.ndarray,
    sr: int,
    hop_length: int = 512,
) -> List[float]:
    """
    Detect structural segment boundaries using spectral novelty.

    Args:
        y: Audio signal
        sr: Sample rate
        hop_length: Hop length

    Returns:
        List of boundary times in seconds
    """
    # Compute mel spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop_length, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)

    # Compute spectral novelty (flux)
    novelty = np.zeros(S_db.shape[1])
    for i in range(1, S_db.shape[1]):
        diff = S_db[:, i] - S_db[:, i - 1]
        novelty[i] = np.sum(np.maximum(0, diff))  # Half-wave rectified

    # Smooth novelty
    smooth_frames = int(0.5 * sr / hop_length)
    if smooth_frames > 1:
        novelty = uniform_filter1d(novelty, size=smooth_frames)

    # Find peaks
    times = librosa.frames_to_time(np.arange(len(novelty)), sr=sr, hop_length=hop_length)
    threshold = np.percentile(novelty, 85)
    min_distance = int(4.0 * sr / hop_length)  # At least 4 seconds between boundaries

    peak_indices = []
    for i in range(1, len(novelty) - 1):
        if novelty[i] > threshold and novelty[i] > novelty[i - 1] and novelty[i] > novelty[i + 1]:
            if not peak_indices or (i - peak_indices[-1]) >= min_distance:
                peak_indices.append(i)

    return [float(times[i]) for i in peak_indices]


def detect_drops(
    rms_norm: np.ndarray,
    times: np.ndarray,
    boundaries: List[float],
    energy_increase_threshold: float = 0.3,
) -> List[float]:
    """
    Detect drop points (sudden energy increases).

    Args:
        rms_norm: Normalized RMS curve
        times: Time points
        boundaries: Segment boundary times
        energy_increase_threshold: Minimum energy increase to qualify as drop

    Returns:
        List of drop times
    """
    drops = []

    for boundary_time in boundaries:
        # Find boundary index
        boundary_idx = np.searchsorted(times, boundary_time)
        if boundary_idx >= len(rms_norm) - 1 or boundary_idx < 1:
            continue

        # Compute energy before and after
        window = int(len(rms_norm) * 0.02)  # 2% of track
        before_start = max(0, boundary_idx - window)
        after_end = min(len(rms_norm), boundary_idx + window)

        energy_before = np.mean(rms_norm[before_start:boundary_idx])
        energy_after = np.mean(rms_norm[boundary_idx:after_end])

        # Check for significant increase
        energy_delta = energy_after - energy_before

        if energy_delta > energy_increase_threshold:
            # Also check that energy after is high (not just an increase from very low)
            if energy_after > 0.5:
                drops.append(boundary_time)

    return drops


def detect_breakdowns(
    rms_norm: np.ndarray,
    times: np.ndarray,
    low_energy_threshold: float = 0.35,
    min_duration_seconds: float = 4.0,
) -> List[Tuple[float, float]]:
    """
    Detect breakdown sections (sustained low energy).

    Args:
        rms_norm: Normalized RMS curve
        times: Time points
        low_energy_threshold: Maximum energy to qualify as breakdown
        min_duration_seconds: Minimum breakdown duration

    Returns:
        List of (start, end) tuples
    """
    if len(times) < 2:
        return []

    dt = times[1] - times[0]
    min_frames = int(min_duration_seconds / dt)

    breakdowns = []
    in_breakdown = False
    breakdown_start = 0

    for i, energy in enumerate(rms_norm):
        if energy < low_energy_threshold:
            if not in_breakdown:
                in_breakdown = True
                breakdown_start = i
        else:
            if in_breakdown:
                duration = i - breakdown_start
                if duration >= min_frames:
                    breakdowns.append((float(times[breakdown_start]), float(times[i])))
                in_breakdown = False

    # Handle case where track ends in breakdown
    if in_breakdown and (len(rms_norm) - breakdown_start) >= min_frames:
        breakdowns.append((float(times[breakdown_start]), float(times[-1])))

    return breakdowns


def detect_builds(
    rms_norm: np.ndarray,
    times: np.ndarray,
    drops: List[float],
    max_build_duration: float = 32.0,
    min_build_duration: float = 4.0,
) -> List[Tuple[float, float]]:
    """
    Detect build-up sections preceding drops.

    Args:
        rms_norm: Normalized RMS curve
        times: Time points
        drops: Detected drop times
        max_build_duration: Maximum build duration
        min_build_duration: Minimum build duration

    Returns:
        List of (start, end) tuples
    """
    builds = []

    for drop_time in drops:
        drop_idx = np.searchsorted(times, drop_time)
        if drop_idx < 1:
            continue

        # Look backward for build start
        dt = times[1] - times[0] if len(times) > 1 else 1.0
        max_frames = int(max_build_duration / dt)
        min_frames = int(min_build_duration / dt)

        start_idx = max(0, drop_idx - max_frames)

        # Find where energy starts ramping up
        segment = rms_norm[start_idx:drop_idx]
        if len(segment) < min_frames:
            continue

        # Look for sustained increase
        # Simple approach: find where derivative becomes consistently positive
        deriv = np.diff(segment)
        smooth_deriv = uniform_filter1d(deriv, size=max(1, len(deriv) // 4))

        build_start_rel = 0
        for i in range(len(smooth_deriv) - min_frames):
            # Check if derivative is positive for sustained period
            if np.mean(smooth_deriv[i : i + min_frames]) > 0:
                build_start_rel = i
                break

        build_start = start_idx + build_start_rel
        if drop_idx - build_start >= min_frames:
            builds.append((float(times[build_start]), drop_time))

    return builds


def detect_intro_end(
    rms_norm: np.ndarray,
    times: np.ndarray,
    duration: float,
    max_intro_fraction: float = 0.15,
) -> Optional[float]:
    """
    Detect where the intro ends (first significant energy increase).

    Args:
        rms_norm: Normalized RMS curve
        times: Time points
        duration: Total track duration
        max_intro_fraction: Maximum fraction of track to consider as intro

    Returns:
        Intro end time or None
    """
    max_intro_time = duration * max_intro_fraction
    max_idx = np.searchsorted(times, max_intro_time)

    if max_idx < 2:
        return None

    # Find first significant energy increase
    segment = rms_norm[:max_idx]
    threshold = np.percentile(segment, 75)

    for i in range(len(segment)):
        if segment[i] > threshold:
            # Verify it's a sustained increase
            if i + 5 < len(segment):
                if np.mean(segment[i : i + 5]) > threshold:
                    return float(times[i])
            else:
                return float(times[i])

    return None


def detect_outro_start(
    rms_norm: np.ndarray,
    times: np.ndarray,
    duration: float,
    max_outro_fraction: float = 0.15,
) -> Optional[float]:
    """
    Detect where the outro starts (sustained energy decrease at end).

    Args:
        rms_norm: Normalized RMS curve
        times: Time points
        duration: Total track duration
        max_outro_fraction: Maximum fraction of track to consider as outro

    Returns:
        Outro start time or None
    """
    min_outro_time = duration * (1 - max_outro_fraction)
    min_idx = np.searchsorted(times, min_outro_time)

    if min_idx >= len(rms_norm) - 2:
        return None

    # Find where energy starts declining
    segment = rms_norm[min_idx:]
    threshold = np.percentile(segment, 50)

    # Look for sustained decrease
    for i in range(len(segment) - 1):
        if segment[i] > threshold:
            # Check if energy decreases after this point
            remaining = segment[i:]
            if len(remaining) > 5:
                if np.mean(remaining[-5:]) < np.mean(remaining[:5]):
                    return float(times[min_idx + i])

    return None
