"""
Audio Analyzer - DJ-oriented audio classification using librosa.

This package provides tools for analyzing audio files to extract
DJ-relevant features similar to Spotify's Audio Features API.
"""

__version__ = "0.1.0"

from audio_analyzer.models import (
    AnalysisResult,
    DJMetrics,
    SpotifyStyleFeatures,
    TrackStructure,
)
from audio_analyzer.analysis.pipeline import AudioAnalyzer

__all__ = [
    "AudioAnalyzer",
    "AnalysisResult",
    "DJMetrics",
    "SpotifyStyleFeatures",
    "TrackStructure",
]
