"""Spotify-style audio feature classifiers."""

import numpy as np

from audio_analyzer.features.spectral import SpectralFeatures
from audio_analyzer.features.rhythm import RhythmFeatures
from audio_analyzer.features.energy import EnergyFeatures
from audio_analyzer.features.harmonic import HarmonicFeatures
from audio_analyzer.features.vocal import VocalFeatures
from audio_analyzer.models import SpotifyStyleFeatures


def compute_energy(
    spectral: SpectralFeatures,
    energy: EnergyFeatures,
    rhythm: RhythmFeatures,
) -> float:
    """
    Compute energy score (0-1).

    Energy represents perceived intensity and activity.
    High energy = loud, fast, noisy.

    Args:
        spectral: Spectral features
        energy: Energy features
        rhythm: Rhythm features

    Returns:
        Energy score 0-1
    """
    components = []

    # RMS energy (normalized)
    # Typical RMS values are 0.01-0.3, scale to 0-1
    rms_score = min(1.0, energy.rms_mean * 5)
    components.append(rms_score * 0.3)

    # Dynamic range (less dynamic = more compressed = higher energy feel)
    # Invert: high dynamic range = lower energy score
    # Typical range 10-40 dB
    dr_score = 1.0 - min(1.0, energy.dynamic_range / 40)
    components.append(dr_score * 0.15)

    # Spectral centroid (brightness correlates with energy)
    # Typical values 1000-4000 Hz
    brightness_score = min(1.0, spectral.centroid_mean / 4000)
    components.append(brightness_score * 0.15)

    # Onset rate (more onsets = more energy)
    onset_score = min(1.0, rhythm.onset_strength_mean * 3)
    components.append(onset_score * 0.2)

    # Tempo contribution (faster = more energetic)
    # Scale: 60 BPM = 0, 180 BPM = 1
    tempo_score = min(1.0, max(0.0, (rhythm.tempo - 60) / 120))
    components.append(tempo_score * 0.2)

    return float(np.clip(sum(components), 0, 1))


def compute_danceability(
    rhythm: RhythmFeatures,
    energy: EnergyFeatures,
) -> float:
    """
    Compute danceability score (0-1).

    Based on tempo, rhythm stability, beat strength, and regularity.

    Args:
        rhythm: Rhythm features
        energy: Energy features

    Returns:
        Danceability score 0-1
    """
    components = []

    # Tempo in optimal dance range (100-130 BPM)
    # Peak at 120 BPM
    tempo_diff = abs(rhythm.tempo - 120)
    if tempo_diff <= 20:
        tempo_score = 1.0 - (tempo_diff / 40)
    else:
        tempo_score = max(0.0, 0.5 - (tempo_diff - 20) / 60)
    components.append(tempo_score * 0.25)

    # Beat regularity / stability
    components.append(rhythm.tempo_stability * 0.25)

    # Pulse clarity (how clear the beat is)
    components.append(rhythm.pulse_clarity * 0.2)

    # Tempo confidence (strong beat detection)
    components.append(rhythm.tempo_confidence * 0.15)

    # Energy consistency (steady energy = more danceable)
    if energy.rms_mean > 0:
        energy_consistency = 1.0 - min(1.0, energy.rms_std / energy.rms_mean)
    else:
        energy_consistency = 0.0
    components.append(energy_consistency * 0.15)

    return float(np.clip(sum(components), 0, 1))


def compute_acousticness(spectral: SpectralFeatures) -> float:
    """
    Compute acousticness score (0-1).

    Confidence that the track is acoustic (not electronic).

    Args:
        spectral: Spectral features

    Returns:
        Acousticness score 0-1
    """
    components = []

    # Spectral flatness (electronic sounds are often flatter)
    # Low flatness = more acoustic
    flatness_score = 1.0 - min(1.0, spectral.flatness_mean * 5)
    components.append(flatness_score * 0.4)

    # Zero-crossing rate (acoustic instruments have lower ZCR typically)
    # High ZCR often indicates noise/electronic elements
    zcr_score = 1.0 - min(1.0, spectral.zcr_mean * 10)
    components.append(zcr_score * 0.2)

    # Spectral contrast (acoustic has more contrast typically)
    contrast_mean = np.mean(spectral.contrast_mean)
    contrast_score = min(1.0, contrast_mean / 30)
    components.append(contrast_score * 0.2)

    # Band energy distribution (acoustic tends to have less sub-bass)
    sub_bass = spectral.band_energies.get("sub_bass", 0)
    # Less sub-bass = more acoustic
    sub_bass_score = 1.0 - min(1.0, sub_bass * 5)
    components.append(sub_bass_score * 0.2)

    return float(np.clip(sum(components), 0, 1))


def compute_instrumentalness(vocal: VocalFeatures) -> float:
    """
    Compute instrumentalness score (0-1).

    Predicts whether a track contains no vocals.

    Args:
        vocal: Vocal detection features

    Returns:
        Instrumentalness score 0-1 (1 = no vocals)
    """
    # Simply invert vocal ratio
    return float(np.clip(1.0 - vocal.vocal_ratio, 0, 1))


def compute_valence(
    harmonic: HarmonicFeatures,
    rhythm: RhythmFeatures,
    spectral: SpectralFeatures,
) -> float:
    """
    Compute valence score (0-1).

    Musical positiveness - high valence = happy, cheerful, euphoric.

    Args:
        harmonic: Harmonic features
        rhythm: Rhythm features
        spectral: Spectral features

    Returns:
        Valence score 0-1
    """
    components = []

    # Major mode = more positive
    if harmonic.mode == "major":
        mode_score = 0.7
    else:
        mode_score = 0.3
    components.append(mode_score * 0.35)

    # Tempo (faster = more positive, to a point)
    # Optimal range 100-140 BPM for positivity
    if 100 <= rhythm.tempo <= 140:
        tempo_score = 0.8
    elif rhythm.tempo > 140:
        tempo_score = 0.7
    elif rhythm.tempo > 80:
        tempo_score = 0.5
    else:
        tempo_score = 0.3
    components.append(tempo_score * 0.25)

    # Brightness (brighter = more positive)
    brightness_score = min(1.0, spectral.centroid_mean / 3500)
    components.append(brightness_score * 0.2)

    # Key confidence (strong tonality = more emotionally clear)
    components.append(harmonic.key_confidence * 0.2)

    return float(np.clip(sum(components), 0, 1))


def compute_liveness(
    spectral: SpectralFeatures,
    energy: EnergyFeatures,
) -> float:
    """
    Compute liveness score (0-1).

    Detects presence of audience in the recording.

    Args:
        spectral: Spectral features
        energy: Energy features

    Returns:
        Liveness score 0-1
    """
    # This is challenging without specific crowd noise detection
    # Using proxy features

    components = []

    # Higher spectral variance can indicate room acoustics/crowd
    centroid_var = spectral.centroid_std / (spectral.centroid_mean + 1)
    var_score = min(1.0, centroid_var * 2)
    components.append(var_score * 0.3)

    # Higher dynamic range can indicate live performance
    dr_score = min(1.0, energy.dynamic_range / 30)
    components.append(dr_score * 0.3)

    # Loudness variation (live performances have more variation)
    loudness_var_score = min(1.0, energy.loudness_range / 10)
    components.append(loudness_var_score * 0.2)

    # High frequency noise (crowd, room reflections)
    high_energy = spectral.band_energies.get("high", 0)
    noise_score = min(1.0, high_energy * 4)
    components.append(noise_score * 0.2)

    # Scale down - most tracks aren't live
    base_score = sum(components)
    return float(np.clip(base_score * 0.7, 0, 1))


def compute_all_spotify_features(
    spectral: SpectralFeatures,
    rhythm: RhythmFeatures,
    energy: EnergyFeatures,
    harmonic: HarmonicFeatures,
    vocal: VocalFeatures,
) -> SpotifyStyleFeatures:
    """
    Compute all Spotify-style features.

    Args:
        spectral: Spectral features
        rhythm: Rhythm features
        energy: Energy features
        harmonic: Harmonic features
        vocal: Vocal features

    Returns:
        SpotifyStyleFeatures model
    """
    return SpotifyStyleFeatures(
        energy=compute_energy(spectral, energy, rhythm),
        danceability=compute_danceability(rhythm, energy),
        acousticness=compute_acousticness(spectral),
        instrumentalness=compute_instrumentalness(vocal),
        valence=compute_valence(harmonic, rhythm, spectral),
        liveness=compute_liveness(spectral, energy),
    )
