"""Spectral feature extraction."""

from dataclasses import dataclass
from typing import Optional

import librosa
import numpy as np


@dataclass
class SpectralFeatures:
    """Spectral characteristics of audio."""

    centroid_mean: float  # Brightness (Hz)
    centroid_std: float
    bandwidth_mean: float  # Spectral spread (Hz)
    bandwidth_std: float
    rolloff_mean: float  # High frequency content (Hz)
    rolloff_std: float
    flatness_mean: float  # Noisiness (0-1)
    flatness_std: float
    contrast_mean: np.ndarray  # Per-band contrast (7 bands)
    zcr_mean: float  # Zero-crossing rate
    zcr_std: float
    # Band energies for frequency weight classification
    band_energies: dict[str, float]


# Frequency bands for DJ analysis
FREQUENCY_BANDS = {
    "sub_bass": (20, 60),
    "bass": (60, 250),
    "low_mid": (250, 500),
    "mid": (500, 2000),
    "high_mid": (2000, 6000),
    "high": (6000, 20000),
}


def extract_spectral(
    y: np.ndarray,
    sr: int,
    hop_length: int = 512,
    n_fft: int = 2048,
) -> SpectralFeatures:
    """
    Extract spectral features from audio signal.

    Args:
        y: Audio signal
        sr: Sample rate
        hop_length: Hop length for STFT
        n_fft: FFT window size

    Returns:
        SpectralFeatures dataclass
    """
    # Compute STFT once for efficiency
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))

    # Spectral centroid (brightness)
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]

    # Spectral bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]

    # Spectral rolloff (85th percentile)
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0]

    # Spectral flatness (tonality vs noise)
    flatness = librosa.feature.spectral_flatness(S=S)[0]

    # Spectral contrast (7 bands)
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr, n_bands=6)

    # Zero-crossing rate
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop_length)[0]

    # Compute band energies
    band_energies = compute_band_energies(y, sr, n_fft=n_fft)

    return SpectralFeatures(
        centroid_mean=float(np.mean(centroid)),
        centroid_std=float(np.std(centroid)),
        bandwidth_mean=float(np.mean(bandwidth)),
        bandwidth_std=float(np.std(bandwidth)),
        rolloff_mean=float(np.mean(rolloff)),
        rolloff_std=float(np.std(rolloff)),
        flatness_mean=float(np.mean(flatness)),
        flatness_std=float(np.std(flatness)),
        contrast_mean=np.mean(contrast, axis=1),
        zcr_mean=float(np.mean(zcr)),
        zcr_std=float(np.std(zcr)),
        band_energies=band_energies,
    )


def compute_band_energies(
    y: np.ndarray,
    sr: int,
    n_fft: int = 2048,
) -> dict[str, float]:
    """
    Compute energy in each frequency band.

    Args:
        y: Audio signal
        sr: Sample rate
        n_fft: FFT window size

    Returns:
        Dictionary of normalized band energies (0-1 each, sum to 1)
    """
    # Compute power spectrum
    S = np.abs(librosa.stft(y, n_fft=n_fft)) ** 2

    # Frequency bins
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    band_energies = {}
    total_energy = 0.0

    for band_name, (low_freq, high_freq) in FREQUENCY_BANDS.items():
        # Find frequency bin indices
        low_idx = np.searchsorted(freqs, low_freq)
        high_idx = np.searchsorted(freqs, high_freq)

        # Sum energy in band
        band_energy = float(np.sum(S[low_idx:high_idx, :]))
        band_energies[band_name] = band_energy
        total_energy += band_energy

    # Normalize to proportions
    if total_energy > 0:
        for band_name in band_energies:
            band_energies[band_name] /= total_energy

    return band_energies


def classify_frequency_weight(band_energies: dict[str, float]) -> str:
    """
    Classify track by frequency distribution.

    Args:
        band_energies: Normalized band energy dict

    Returns:
        Classification: bass_heavy, bright, mid_focused, or balanced
    """
    sub_bass = band_energies.get("sub_bass", 0)
    bass = band_energies.get("bass", 0)
    high = band_energies.get("high", 0)
    high_mid = band_energies.get("high_mid", 0)
    mid = band_energies.get("mid", 0)

    # Heavy bass presence
    if sub_bass + bass > 0.45:
        return "bass_heavy"

    # Bright/trebly
    if high + high_mid > 0.35:
        return "bright"

    # Mid-focused (common in vocal tracks)
    if mid > 0.35:
        return "mid_focused"

    return "balanced"
