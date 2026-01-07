"""Vocal detection feature extraction."""

from dataclasses import dataclass
from typing import List, Tuple

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d


@dataclass
class VocalFeatures:
    """Vocal presence characteristics."""

    has_vocals: bool  # Whether vocals are detected
    vocal_ratio: float  # Fraction of track with vocals (0-1)
    vocal_segments: List[Tuple[float, float]]  # (start, end) pairs
    vocal_probability_curve: np.ndarray  # Per-frame vocal probability
    vocal_times: np.ndarray  # Time points for probability curve


# Vocal frequency range (Hz)
VOCAL_LOW = 300
VOCAL_HIGH = 3400

# Extended presence range for harmonics
VOCAL_PRESENCE_LOW = 1000
VOCAL_PRESENCE_HIGH = 4000


def extract_vocal(
    y: np.ndarray,
    sr: int,
    hop_length: int = 512,
    n_fft: int = 2048,
) -> VocalFeatures:
    """
    Extract vocal detection features from audio.

    Args:
        y: Audio signal
        sr: Sample rate
        hop_length: Hop length
        n_fft: FFT size

    Returns:
        VocalFeatures dataclass
    """
    # Compute spectrogram
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop_length)

    # Compute per-frame vocal probability
    vocal_prob = compute_vocal_probability(S, freqs, sr)

    # Smooth the probability curve
    smooth_frames = int(0.5 * sr / hop_length)
    if smooth_frames > 1:
        vocal_prob_smooth = uniform_filter1d(vocal_prob, size=smooth_frames)
    else:
        vocal_prob_smooth = vocal_prob

    # Threshold for vocal detection
    threshold = 0.5

    # Detect vocal segments
    vocal_segments = detect_vocal_segments(
        vocal_prob_smooth, times, threshold=threshold, min_duration=1.0
    )

    # Calculate overall vocal ratio
    vocal_frames = np.sum(vocal_prob_smooth > threshold)
    vocal_ratio = float(vocal_frames / len(vocal_prob_smooth)) if len(vocal_prob_smooth) > 0 else 0.0

    has_vocals = vocal_ratio > 0.1  # At least 10% vocals

    return VocalFeatures(
        has_vocals=has_vocals,
        vocal_ratio=vocal_ratio,
        vocal_segments=vocal_segments,
        vocal_probability_curve=vocal_prob_smooth,
        vocal_times=times,
    )


def compute_vocal_probability(
    S: np.ndarray,
    freqs: np.ndarray,
    sr: int,
) -> np.ndarray:
    """
    Compute per-frame vocal presence probability.

    Uses multiple heuristics:
    1. Energy ratio in vocal frequency range
    2. Spectral flatness in vocal range (vocals are less flat)
    3. Harmonic structure detection

    Args:
        S: Magnitude spectrogram
        freqs: Frequency bins
        sr: Sample rate

    Returns:
        Per-frame vocal probability (0-1)
    """
    n_frames = S.shape[1]
    vocal_prob = np.zeros(n_frames)

    # Get vocal frequency band indices
    vocal_low_idx = np.searchsorted(freqs, VOCAL_LOW)
    vocal_high_idx = np.searchsorted(freqs, VOCAL_HIGH)
    presence_low_idx = np.searchsorted(freqs, VOCAL_PRESENCE_LOW)
    presence_high_idx = np.searchsorted(freqs, VOCAL_PRESENCE_HIGH)

    # Total energy per frame
    total_energy = np.sum(S**2, axis=0) + 1e-10

    # Energy in vocal band
    vocal_energy = np.sum(S[vocal_low_idx:vocal_high_idx, :] ** 2, axis=0)
    vocal_ratio = vocal_energy / total_energy

    # Energy in presence band
    presence_energy = np.sum(S[presence_low_idx:presence_high_idx, :] ** 2, axis=0)
    presence_ratio = presence_energy / total_energy

    # Spectral flatness in vocal band
    vocal_band = S[vocal_low_idx:vocal_high_idx, :]
    geometric_mean = np.exp(np.mean(np.log(vocal_band + 1e-10), axis=0))
    arithmetic_mean = np.mean(vocal_band, axis=0) + 1e-10
    flatness = geometric_mean / arithmetic_mean

    # Vocals tend to have lower flatness (more tonal)
    tonality = 1 - flatness

    # Spectral flux in vocal range (vocals have more variation)
    flux = np.zeros(n_frames)
    for i in range(1, n_frames):
        diff = vocal_band[:, i] - vocal_band[:, i - 1]
        flux[i] = np.mean(np.abs(diff))
    flux = flux / (np.max(flux) + 1e-10)

    # Combine features
    # Higher weight to vocal ratio and tonality
    vocal_prob = (
        0.35 * np.clip(vocal_ratio * 3, 0, 1)  # Vocal band energy
        + 0.25 * np.clip(presence_ratio * 4, 0, 1)  # Presence energy
        + 0.25 * tonality  # Tonal character
        + 0.15 * flux  # Spectral variation
    )

    return np.clip(vocal_prob, 0, 1)


def detect_vocal_segments(
    vocal_prob: np.ndarray,
    times: np.ndarray,
    threshold: float = 0.5,
    min_duration: float = 1.0,
) -> List[Tuple[float, float]]:
    """
    Detect continuous vocal segments.

    Args:
        vocal_prob: Per-frame vocal probability
        times: Time points
        threshold: Minimum probability to consider as vocal
        min_duration: Minimum segment duration in seconds

    Returns:
        List of (start, end) tuples
    """
    if len(times) < 2:
        return []

    dt = times[1] - times[0]
    min_frames = int(min_duration / dt)

    segments = []
    in_vocal = False
    segment_start = 0

    for i, prob in enumerate(vocal_prob):
        if prob >= threshold:
            if not in_vocal:
                in_vocal = True
                segment_start = i
        else:
            if in_vocal:
                duration = i - segment_start
                if duration >= min_frames:
                    segments.append((float(times[segment_start]), float(times[i])))
                in_vocal = False

    # Handle case where track ends in vocal
    if in_vocal and (len(vocal_prob) - segment_start) >= min_frames:
        segments.append((float(times[segment_start]), float(times[-1])))

    return segments


def compute_vocal_band_energy(
    y: np.ndarray,
    sr: int,
    n_fft: int = 2048,
) -> float:
    """
    Compute normalized energy in vocal frequency band.

    Args:
        y: Audio signal
        sr: Sample rate
        n_fft: FFT size

    Returns:
        Vocal band energy ratio (0-1)
    """
    S = np.abs(librosa.stft(y, n_fft=n_fft))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    vocal_low_idx = np.searchsorted(freqs, VOCAL_LOW)
    vocal_high_idx = np.searchsorted(freqs, VOCAL_HIGH)

    total_energy = np.sum(S**2)
    vocal_energy = np.sum(S[vocal_low_idx:vocal_high_idx, :] ** 2)

    if total_energy > 0:
        return float(vocal_energy / total_energy)
    return 0.0
