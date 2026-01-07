"""Tests for feature extraction modules."""

import numpy as np
import pytest

from audio_analyzer.features.spectral import extract_spectral, compute_band_energies, classify_frequency_weight
from audio_analyzer.features.rhythm import extract_rhythm
from audio_analyzer.features.energy import extract_energy, normalize_energy_curve
from audio_analyzer.features.harmonic import extract_harmonic, detect_key, to_camelot, camelot_compatible
from audio_analyzer.features.vocal import extract_vocal


class TestSpectralFeatures:
    """Tests for spectral feature extraction."""

    def test_extract_spectral_shape(self, sine_wave, sample_rate):
        """Should extract valid spectral features."""
        features = extract_spectral(sine_wave, sample_rate)

        assert features.centroid_mean > 0
        assert features.bandwidth_mean > 0
        assert features.rolloff_mean > 0
        assert 0 <= features.flatness_mean <= 1
        assert len(features.contrast_mean) == 7  # 6 bands + 1

    def test_sine_wave_centroid(self, sample_rate):
        """Sine wave centroid should be near its frequency."""
        frequency = 1000  # Hz
        duration = 2.0
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        y = 0.5 * np.sin(2 * np.pi * frequency * t).astype(np.float32)

        features = extract_spectral(y, sample_rate)

        # Centroid should be close to the sine frequency
        assert abs(features.centroid_mean - frequency) < 200

    def test_noise_flatness(self, white_noise, sample_rate):
        """White noise should have high flatness."""
        features = extract_spectral(white_noise, sample_rate)

        # Noise should be relatively flat
        assert features.flatness_mean > 0.1

    def test_band_energies_sum(self, complex_wave, sample_rate):
        """Band energies should sum to approximately 1."""
        energies = compute_band_energies(complex_wave, sample_rate)

        total = sum(energies.values())
        assert total == pytest.approx(1.0, rel=0.01)

    def test_frequency_weight_classification(self):
        """Should classify frequency weight correctly."""
        # Bass heavy
        bass_heavy = {"sub_bass": 0.3, "bass": 0.25, "low_mid": 0.15, "mid": 0.15, "high_mid": 0.1, "high": 0.05}
        assert classify_frequency_weight(bass_heavy) == "bass_heavy"

        # Bright
        bright = {"sub_bass": 0.05, "bass": 0.1, "low_mid": 0.15, "mid": 0.2, "high_mid": 0.25, "high": 0.25}
        assert classify_frequency_weight(bright) == "bright"


class TestRhythmFeatures:
    """Tests for rhythm feature extraction."""

    def test_extract_rhythm_shape(self, rhythmic_wave, sample_rate):
        """Should extract valid rhythm features."""
        features = extract_rhythm(rhythmic_wave, sample_rate)

        assert features.tempo > 0
        assert 0 <= features.tempo_confidence <= 1
        assert 0 <= features.tempo_stability <= 1
        assert len(features.beat_times) > 0

    def test_tempo_detection(self, sample_rate):
        """Should detect tempo reasonably close to actual."""
        # Create 120 BPM pattern
        duration = 10.0
        bpm = 120
        beat_interval = 60.0 / bpm
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

        y = np.zeros_like(t)
        for beat_time in np.arange(0, duration, beat_interval):
            beat_sample = int(beat_time * sample_rate)
            if beat_sample < len(y) - 50:
                y[beat_sample : beat_sample + 50] = 0.8

        y = y.astype(np.float32)
        features = extract_rhythm(y, sample_rate)

        # Allow for octave errors (60 or 120)
        assert features.tempo == pytest.approx(120, rel=0.15) or features.tempo == pytest.approx(60, rel=0.15)


class TestEnergyFeatures:
    """Tests for energy feature extraction."""

    def test_extract_energy_shape(self, sine_wave, sample_rate):
        """Should extract valid energy features."""
        features = extract_energy(sine_wave, sample_rate)

        assert features.rms_mean > 0
        assert features.rms_std >= 0
        assert features.dynamic_range >= 0
        assert len(features.rms_curve) > 0
        assert len(features.rms_times) == len(features.rms_curve)

    def test_silent_audio_energy(self, silent_audio, sample_rate):
        """Silent audio should have near-zero energy."""
        features = extract_energy(silent_audio, sample_rate)

        assert features.rms_mean < 0.001

    def test_normalize_energy_curve(self):
        """Should normalize to 0-1 range."""
        rms = np.array([0.1, 0.5, 0.3, 0.8, 0.2])
        normalized = normalize_energy_curve(rms)

        assert np.min(normalized) == pytest.approx(0.0)
        assert np.max(normalized) == pytest.approx(1.0)


class TestHarmonicFeatures:
    """Tests for harmonic feature extraction."""

    def test_extract_harmonic_shape(self, complex_wave, sample_rate):
        """Should extract valid harmonic features."""
        features = extract_harmonic(complex_wave, sample_rate)

        assert features.key in ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        assert features.mode in ["major", "minor"]
        assert 0 <= features.key_confidence <= 1
        assert len(features.chroma_mean) == 12

    def test_camelot_mapping(self):
        """Should correctly map keys to Camelot."""
        assert to_camelot("C", "major") == "8B"
        assert to_camelot("A", "minor") == "8A"
        assert to_camelot("G", "major") == "9B"
        assert to_camelot("D", "minor") == "7A"

    def test_camelot_compatible(self):
        """Should correctly identify compatible keys."""
        # Same key
        assert camelot_compatible("8A", "8A") is True

        # Same number, different letter
        assert camelot_compatible("8A", "8B") is True

        # Adjacent numbers
        assert camelot_compatible("8A", "7A") is True
        assert camelot_compatible("8A", "9A") is True

        # Wraparound
        assert camelot_compatible("1A", "12A") is True

        # Not compatible
        assert camelot_compatible("8A", "5A") is False
        assert camelot_compatible("8A", "10B") is False


class TestVocalFeatures:
    """Tests for vocal feature extraction."""

    def test_extract_vocal_shape(self, sine_wave, sample_rate):
        """Should extract valid vocal features."""
        features = extract_vocal(sine_wave, sample_rate)

        assert isinstance(features.has_vocals, bool)
        assert 0 <= features.vocal_ratio <= 1
        assert len(features.vocal_probability_curve) > 0

    def test_low_freq_no_vocals(self, sample_rate):
        """Low frequency sine (outside vocal range) should have lower vocal detection."""
        # Use 100Hz which is below the vocal range (300-3400Hz)
        duration = 5.0
        frequency = 100  # Hz - below vocal range
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        y = 0.5 * np.sin(2 * np.pi * frequency * t).astype(np.float32)

        features = extract_vocal(y, sample_rate)

        # Low frequency should have lower vocal ratio than mid-frequency
        # (though the algorithm may still detect some due to harmonics)
        assert features.vocal_ratio < 0.8
