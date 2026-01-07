"""Tests for the analysis pipeline."""

import numpy as np
import pytest
import tempfile
from pathlib import Path

from audio_analyzer.analysis.pipeline import AudioAnalyzer
from audio_analyzer.models import AnalysisResult, SpotifyStyleFeatures, DJMetrics, TrackStructure


class TestAudioAnalyzer:
    """Tests for AudioAnalyzer class."""

    def test_init(self):
        """Should initialize with default parameters."""
        analyzer = AudioAnalyzer()

        assert analyzer.sample_rate == 22050
        assert analyzer.hop_length == 512
        assert analyzer.cache is not None

    def test_init_custom_params(self):
        """Should accept custom parameters."""
        analyzer = AudioAnalyzer(
            sample_rate=44100,
            hop_length=1024,
            use_cache=False,
        )

        assert analyzer.sample_rate == 44100
        assert analyzer.hop_length == 1024

    def test_analyze_nonexistent_file(self):
        """Should raise FileNotFoundError for nonexistent file."""
        analyzer = AudioAnalyzer(use_cache=False)

        with pytest.raises(FileNotFoundError):
            analyzer.analyze("/nonexistent/file.mp3")

    def test_analyze_unsupported_format(self, tmp_path):
        """Should raise ValueError for unsupported format."""
        fake_file = tmp_path / "test.txt"
        fake_file.write_text("not audio")

        analyzer = AudioAnalyzer(use_cache=False)

        with pytest.raises(ValueError):
            analyzer.analyze(fake_file)


class TestAnalysisResult:
    """Tests for AnalysisResult model."""

    def test_result_structure(self):
        """Should create valid result structure."""
        result = AnalysisResult(
            filename="test.mp3",
            duration_seconds=180.0,
            sample_rate=22050,
            spotify_style=SpotifyStyleFeatures(
                energy=0.75,
                danceability=0.82,
                acousticness=0.15,
                instrumentalness=0.45,
                valence=0.6,
                liveness=0.1,
            ),
            dj_metrics=DJMetrics(
                bpm=128.0,
                bpm_stability=0.95,
                key="8A",
                key_confidence=0.85,
                mix_in_score=0.9,
                mix_out_score=0.85,
                frequency_weight="balanced",
                groove_type="four_on_floor",
            ),
            structure=TrackStructure(
                drops=[64.0, 192.0],
                breakdowns=[(96.0, 128.0)],
                vocal_segments=[(32.0, 64.0)],
                build_sections=[(48.0, 64.0)],
                intro_end=16.0,
                outro_start=240.0,
            ),
        )

        assert result.filename == "test.mp3"
        assert result.duration_seconds == 180.0
        assert result.spotify_style.energy == 0.75
        assert result.dj_metrics.bpm == 128.0
        assert len(result.structure.drops) == 2

    def test_result_to_dict(self):
        """Should convert to dictionary."""
        result = AnalysisResult(
            filename="test.mp3",
            duration_seconds=60.0,
            sample_rate=22050,
            spotify_style=SpotifyStyleFeatures(
                energy=0.5, danceability=0.5, acousticness=0.5,
                instrumentalness=0.5, valence=0.5, liveness=0.5,
            ),
            dj_metrics=DJMetrics(
                bpm=120.0, bpm_stability=0.9, key="8A", key_confidence=0.8,
                mix_in_score=0.8, mix_out_score=0.8,
                frequency_weight="balanced", groove_type="four_on_floor",
            ),
            structure=TrackStructure(),
        )

        data = result.to_dict()

        assert isinstance(data, dict)
        assert data["filename"] == "test.mp3"
        assert "spotify_style" in data
        assert "dj_metrics" in data


class TestSpotifyStyleFeatures:
    """Tests for SpotifyStyleFeatures model."""

    def test_valid_range(self):
        """Should accept values in 0-1 range."""
        features = SpotifyStyleFeatures(
            energy=0.0,
            danceability=1.0,
            acousticness=0.5,
            instrumentalness=0.25,
            valence=0.75,
            liveness=0.1,
        )

        assert features.energy == 0.0
        assert features.danceability == 1.0

    def test_invalid_range(self):
        """Should reject values outside 0-1 range."""
        with pytest.raises(ValueError):
            SpotifyStyleFeatures(
                energy=1.5,  # Invalid
                danceability=0.5,
                acousticness=0.5,
                instrumentalness=0.5,
                valence=0.5,
                liveness=0.5,
            )


class TestDJMetrics:
    """Tests for DJMetrics model."""

    def test_valid_metrics(self):
        """Should accept valid DJ metrics."""
        metrics = DJMetrics(
            bpm=128.0,
            bpm_stability=0.95,
            key="8A",
            key_confidence=0.85,
            mix_in_score=0.9,
            mix_out_score=0.85,
            frequency_weight="bass_heavy",
            groove_type="four_on_floor",
        )

        assert metrics.bpm == 128.0
        assert metrics.key == "8A"

    def test_invalid_bpm(self):
        """Should reject invalid BPM."""
        with pytest.raises(ValueError):
            DJMetrics(
                bpm=-10.0,  # Invalid
                bpm_stability=0.9,
                key="8A",
                key_confidence=0.8,
                mix_in_score=0.8,
                mix_out_score=0.8,
                frequency_weight="balanced",
                groove_type="four_on_floor",
            )
