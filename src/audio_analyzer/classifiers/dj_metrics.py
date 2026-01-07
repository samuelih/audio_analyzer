"""DJ-specific metrics classifiers."""

import numpy as np

from audio_analyzer.features.spectral import SpectralFeatures, classify_frequency_weight as _classify_freq
from audio_analyzer.features.rhythm import RhythmFeatures
from audio_analyzer.features.energy import EnergyFeatures
from audio_analyzer.features.harmonic import HarmonicFeatures
from audio_analyzer.features.structure import StructureFeatures
from audio_analyzer.features.vocal import VocalFeatures, compute_vocal_band_energy
from audio_analyzer.core.loader import segment_audio
from audio_analyzer.models import DJMetrics

import librosa


def compute_mix_in_score(
    y: np.ndarray,
    sr: int,
    duration_seconds: float = 30.0,
) -> float:
    """
    Compute mix-in friendliness score for track intro.

    Good mix-in = clean drums, no vocals, consistent energy.

    Args:
        y: Full audio signal
        sr: Sample rate
        duration_seconds: Intro duration to analyze

    Returns:
        Mix-in score 0-1
    """
    # Extract intro segment
    intro = segment_audio(y, sr, 0, duration_seconds)

    if len(intro) < sr * 2:  # Less than 2 seconds
        return 0.5

    return _compute_mix_score(intro, sr)


def compute_mix_out_score(
    y: np.ndarray,
    sr: int,
    duration_seconds: float = 30.0,
) -> float:
    """
    Compute mix-out friendliness score for track outro.

    Good mix-out = clean drums, no vocals, gradual energy decrease.

    Args:
        y: Full audio signal
        sr: Sample rate
        duration_seconds: Outro duration to analyze

    Returns:
        Mix-out score 0-1
    """
    # Extract outro segment
    outro = segment_audio(y, sr, -duration_seconds, None)

    if len(outro) < sr * 2:  # Less than 2 seconds
        return 0.5

    return _compute_mix_score(outro, sr)


def _compute_mix_score(segment: np.ndarray, sr: int) -> float:
    """
    Compute mix friendliness score for a segment.

    Factors:
    - Low spectral complexity (drums only = cleaner)
    - Strong beat presence
    - Absence of vocals
    - Consistent energy

    Args:
        segment: Audio segment
        sr: Sample rate

    Returns:
        Mix score 0-1
    """
    components = []

    # 1. Spectral flatness (lower = more tonal/complex, higher = simpler/noise-like)
    # For mixing, we want moderate - not too complex
    flatness = librosa.feature.spectral_flatness(y=segment)
    mean_flatness = np.mean(flatness)
    # Moderate flatness is good (0.1-0.4)
    if 0.05 < mean_flatness < 0.5:
        complexity_score = 0.8
    else:
        complexity_score = 0.4
    components.append(complexity_score * 0.25)

    # 2. Beat presence
    onset_env = librosa.onset.onset_strength(y=segment, sr=sr)
    beat_strength = np.mean(onset_env) / (np.std(onset_env) + 0.01)
    beat_score = min(1.0, beat_strength / 3)
    components.append(beat_score * 0.3)

    # 3. Vocal absence
    vocal_energy = compute_vocal_band_energy(segment, sr)
    vocal_score = 1.0 - min(1.0, vocal_energy * 2)
    components.append(vocal_score * 0.25)

    # 4. Energy consistency
    rms = librosa.feature.rms(y=segment)[0]
    if np.mean(rms) > 0:
        energy_cv = np.std(rms) / np.mean(rms)
        consistency_score = 1.0 / (1.0 + energy_cv)
    else:
        consistency_score = 0.5
    components.append(consistency_score * 0.2)

    return float(np.clip(sum(components), 0, 1))


def classify_frequency_weight(spectral: SpectralFeatures) -> str:
    """
    Classify track by frequency distribution.

    Args:
        spectral: Spectral features

    Returns:
        Classification: bass_heavy, bright, mid_focused, or balanced
    """
    return _classify_freq(spectral.band_energies)


def compute_buildability(
    energy: EnergyFeatures,
    structure: StructureFeatures,
) -> float:
    """
    Compute how well energy builds/ramps in the track.

    Args:
        energy: Energy features
        structure: Structure features

    Returns:
        Buildability score 0-1
    """
    components = []

    # Has builds detected
    if structure.builds:
        build_score = min(1.0, len(structure.builds) * 0.3)
        components.append(build_score * 0.4)
    else:
        components.append(0.0)

    # Has drops (indicates dramatic builds)
    if structure.drops:
        drop_score = min(1.0, len(structure.drops) * 0.25)
        components.append(drop_score * 0.3)
    else:
        components.append(0.0)

    # Dynamic range (more dynamic = better builds)
    dr_score = min(1.0, energy.dynamic_range / 25)
    components.append(dr_score * 0.3)

    return float(np.clip(sum(components), 0, 1))


def compute_all_dj_metrics(
    y: np.ndarray,
    sr: int,
    spectral: SpectralFeatures,
    rhythm: RhythmFeatures,
    harmonic: HarmonicFeatures,
    structure: StructureFeatures,
    energy: EnergyFeatures,
) -> DJMetrics:
    """
    Compute all DJ-specific metrics.

    Args:
        y: Audio signal
        sr: Sample rate
        spectral: Spectral features
        rhythm: Rhythm features
        harmonic: Harmonic features
        structure: Structure features
        energy: Energy features

    Returns:
        DJMetrics model
    """
    return DJMetrics(
        bpm=rhythm.tempo,
        bpm_stability=rhythm.tempo_stability,
        key=harmonic.key_camelot,
        key_confidence=harmonic.key_confidence,
        mix_in_score=compute_mix_in_score(y, sr),
        mix_out_score=compute_mix_out_score(y, sr),
        frequency_weight=classify_frequency_weight(spectral),
        groove_type=rhythm.groove_type,
    )
