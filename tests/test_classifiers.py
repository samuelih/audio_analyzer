"""Tests for classifier modules."""

import numpy as np
import pytest

from audio_analyzer.features.spectral import SpectralFeatures
from audio_analyzer.features.rhythm import RhythmFeatures
from audio_analyzer.features.energy import EnergyFeatures
from audio_analyzer.features.harmonic import HarmonicFeatures
from audio_analyzer.features.vocal import VocalFeatures

from audio_analyzer.classifiers.spotify_style import (
    compute_energy,
    compute_danceability,
    compute_acousticness,
    compute_instrumentalness,
    compute_valence,
    compute_liveness,
    compute_all_spotify_features,
)


@pytest.fixture
def mock_spectral():
    """Create mock spectral features."""
    return SpectralFeatures(
        centroid_mean=2500.0,
        centroid_std=500.0,
        bandwidth_mean=2000.0,
        bandwidth_std=300.0,
        rolloff_mean=5000.0,
        rolloff_std=1000.0,
        flatness_mean=0.15,
        flatness_std=0.05,
        contrast_mean=np.array([20, 25, 22, 18, 15, 12, 10]),
        zcr_mean=0.08,
        zcr_std=0.02,
        band_energies={
            "sub_bass": 0.15,
            "bass": 0.2,
            "low_mid": 0.2,
            "mid": 0.25,
            "high_mid": 0.12,
            "high": 0.08,
        },
    )


@pytest.fixture
def mock_rhythm():
    """Create mock rhythm features."""
    return RhythmFeatures(
        tempo=128.0,
        tempo_confidence=0.85,
        beat_frames=np.arange(0, 100, 10),
        beat_times=np.arange(0, 50, 5),
        tempo_stability=0.9,
        tempo_std=1.5,
        onset_strength_mean=0.3,
        onset_strength_std=0.1,
        pulse_clarity=0.75,
        groove_type="four_on_floor",
    )


@pytest.fixture
def mock_energy():
    """Create mock energy features."""
    return EnergyFeatures(
        rms_mean=0.15,
        rms_std=0.05,
        rms_max=0.4,
        rms_curve=np.linspace(0.1, 0.2, 100),
        rms_times=np.linspace(0, 10, 100),
        dynamic_range=15.0,
        peak_to_average=2.5,
        loudness_range=5.0,
    )


@pytest.fixture
def mock_harmonic():
    """Create mock harmonic features."""
    return HarmonicFeatures(
        key="A",
        mode="minor",
        key_name="A minor",
        key_camelot="8A",
        key_confidence=0.8,
        chroma_mean=np.array([0.1, 0.05, 0.1, 0.15, 0.1, 0.05, 0.1, 0.1, 0.05, 0.1, 0.05, 0.05]),
    )


@pytest.fixture
def mock_vocal():
    """Create mock vocal features."""
    return VocalFeatures(
        has_vocals=True,
        vocal_ratio=0.4,
        vocal_segments=[(10.0, 30.0), (60.0, 90.0)],
        vocal_probability_curve=np.random.rand(100),
        vocal_times=np.linspace(0, 100, 100),
    )


class TestSpotifyStyleClassifiers:
    """Tests for Spotify-style classifiers."""

    def test_energy_range(self, mock_spectral, mock_energy, mock_rhythm):
        """Energy should be in 0-1 range."""
        energy = compute_energy(mock_spectral, mock_energy, mock_rhythm)
        assert 0 <= energy <= 1

    def test_danceability_range(self, mock_rhythm, mock_energy):
        """Danceability should be in 0-1 range."""
        danceability = compute_danceability(mock_rhythm, mock_energy)
        assert 0 <= danceability <= 1

    def test_danceability_optimal_tempo(self, mock_energy):
        """120 BPM should score higher than extreme tempos."""
        optimal = RhythmFeatures(
            tempo=120.0, tempo_confidence=0.9, beat_frames=np.array([]),
            beat_times=np.array([]), tempo_stability=0.9, tempo_std=1.0,
            onset_strength_mean=0.3, onset_strength_std=0.1, pulse_clarity=0.8,
            groove_type="four_on_floor",
        )

        slow = RhythmFeatures(
            tempo=70.0, tempo_confidence=0.9, beat_frames=np.array([]),
            beat_times=np.array([]), tempo_stability=0.9, tempo_std=1.0,
            onset_strength_mean=0.3, onset_strength_std=0.1, pulse_clarity=0.8,
            groove_type="four_on_floor",
        )

        assert compute_danceability(optimal, mock_energy) > compute_danceability(slow, mock_energy)

    def test_acousticness_range(self, mock_spectral):
        """Acousticness should be in 0-1 range."""
        acousticness = compute_acousticness(mock_spectral)
        assert 0 <= acousticness <= 1

    def test_instrumentalness_range(self, mock_vocal):
        """Instrumentalness should be in 0-1 range."""
        instrumentalness = compute_instrumentalness(mock_vocal)
        assert 0 <= instrumentalness <= 1

    def test_instrumentalness_inverse_vocals(self):
        """Instrumentalness should be inverse of vocal ratio."""
        with_vocals = VocalFeatures(
            has_vocals=True, vocal_ratio=0.8, vocal_segments=[],
            vocal_probability_curve=np.array([]), vocal_times=np.array([]),
        )
        without_vocals = VocalFeatures(
            has_vocals=False, vocal_ratio=0.1, vocal_segments=[],
            vocal_probability_curve=np.array([]), vocal_times=np.array([]),
        )

        assert compute_instrumentalness(without_vocals) > compute_instrumentalness(with_vocals)

    def test_valence_range(self, mock_harmonic, mock_rhythm, mock_spectral):
        """Valence should be in 0-1 range."""
        valence = compute_valence(mock_harmonic, mock_rhythm, mock_spectral)
        assert 0 <= valence <= 1

    def test_valence_major_higher(self, mock_rhythm, mock_spectral):
        """Major mode should have higher valence than minor."""
        major = HarmonicFeatures(
            key="C", mode="major", key_name="C major", key_camelot="8B",
            key_confidence=0.9, chroma_mean=np.zeros(12),
        )
        minor = HarmonicFeatures(
            key="A", mode="minor", key_name="A minor", key_camelot="8A",
            key_confidence=0.9, chroma_mean=np.zeros(12),
        )

        assert compute_valence(major, mock_rhythm, mock_spectral) > compute_valence(minor, mock_rhythm, mock_spectral)

    def test_liveness_range(self, mock_spectral, mock_energy):
        """Liveness should be in 0-1 range."""
        liveness = compute_liveness(mock_spectral, mock_energy)
        assert 0 <= liveness <= 1

    def test_compute_all_features(self, mock_spectral, mock_rhythm, mock_energy, mock_harmonic, mock_vocal):
        """Should compute all features without error."""
        features = compute_all_spotify_features(
            mock_spectral, mock_rhythm, mock_energy, mock_harmonic, mock_vocal
        )

        assert 0 <= features.energy <= 1
        assert 0 <= features.danceability <= 1
        assert 0 <= features.acousticness <= 1
        assert 0 <= features.instrumentalness <= 1
        assert 0 <= features.valence <= 1
        assert 0 <= features.liveness <= 1
