"""Tests for core loader functionality."""

import numpy as np
import pytest
from pathlib import Path
import tempfile

from audio_analyzer.core.loader import (
    validate_audio,
    segment_audio,
    normalize_audio,
    separate_hpss,
    SUPPORTED_FORMATS,
)


class TestValidateAudio:
    """Tests for validate_audio function."""

    def test_nonexistent_file(self):
        """Should return False for nonexistent file."""
        assert validate_audio("/nonexistent/path/file.mp3") is False

    def test_unsupported_format(self, tmp_path):
        """Should return False for unsupported format."""
        fake_file = tmp_path / "test.txt"
        fake_file.write_text("not audio")
        assert validate_audio(fake_file) is False

    def test_supported_formats(self, tmp_path):
        """Should return True for supported formats (if file exists)."""
        for ext in [".mp3", ".wav", ".flac"]:
            fake_file = tmp_path / f"test{ext}"
            fake_file.write_bytes(b"fake audio content")
            assert validate_audio(fake_file) is True


class TestSegmentAudio:
    """Tests for segment_audio function."""

    def test_basic_segment(self, sample_rate):
        """Should extract correct segment."""
        y = np.arange(sample_rate * 10, dtype=np.float32)  # 10 seconds
        segment = segment_audio(y, sample_rate, 2.0, 5.0)

        expected_length = int(3 * sample_rate)  # 3 seconds
        assert len(segment) == expected_length

    def test_negative_start(self, sample_rate):
        """Should handle negative start (offset from end)."""
        y = np.arange(sample_rate * 10, dtype=np.float32)
        segment = segment_audio(y, sample_rate, -3.0, None)  # Last 3 seconds

        expected_length = int(3 * sample_rate)
        assert len(segment) == expected_length

    def test_none_end(self, sample_rate):
        """Should extend to end when end is None."""
        y = np.arange(sample_rate * 10, dtype=np.float32)
        segment = segment_audio(y, sample_rate, 5.0, None)

        expected_length = int(5 * sample_rate)  # Last 5 seconds
        assert len(segment) == expected_length

    def test_clamp_to_bounds(self, sample_rate):
        """Should clamp to valid range."""
        y = np.arange(sample_rate * 5, dtype=np.float32)
        segment = segment_audio(y, sample_rate, -10.0, 20.0)

        # Should return entire array
        assert len(segment) == len(y)


class TestNormalizeAudio:
    """Tests for normalize_audio function."""

    def test_normalize_range(self):
        """Should normalize to [-1, 1]."""
        y = np.array([0.5, -0.5, 0.25, -0.25])
        normalized = normalize_audio(y)

        assert np.max(normalized) <= 1.0
        assert np.min(normalized) >= -1.0
        assert np.max(np.abs(normalized)) == pytest.approx(1.0)

    def test_normalize_silent(self):
        """Should handle silent audio."""
        y = np.zeros(100)
        normalized = normalize_audio(y)

        assert np.allclose(normalized, 0)


class TestSeparateHPSS:
    """Tests for harmonic-percussive separation."""

    def test_separation_output(self, sine_wave):
        """Should return two arrays of same length."""
        harmonic, percussive = separate_hpss(sine_wave)

        assert len(harmonic) == len(sine_wave)
        assert len(percussive) == len(sine_wave)

    def test_sine_mostly_harmonic(self, sine_wave):
        """Sine wave should be mostly harmonic."""
        harmonic, percussive = separate_hpss(sine_wave)

        harmonic_energy = np.sum(harmonic ** 2)
        percussive_energy = np.sum(percussive ** 2)

        # Harmonic should dominate for pure sine
        assert harmonic_energy > percussive_energy
