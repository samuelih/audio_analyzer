"""Data models for audio analysis results."""

from typing import Optional
from pydantic import BaseModel, Field
import numpy as np


class SpotifyStyleFeatures(BaseModel):
    """Spotify-style audio features normalized to 0.0-1.0 range."""

    energy: float = Field(ge=0.0, le=1.0, description="Perceptual intensity and activity")
    danceability: float = Field(ge=0.0, le=1.0, description="Suitability for dancing")
    acousticness: float = Field(ge=0.0, le=1.0, description="Confidence track is acoustic")
    instrumentalness: float = Field(ge=0.0, le=1.0, description="Confidence no vocals present")
    valence: float = Field(ge=0.0, le=1.0, description="Musical positiveness")
    liveness: float = Field(ge=0.0, le=1.0, description="Presence of audience")

    model_config = {"frozen": True}


class DJMetrics(BaseModel):
    """DJ-specific metrics for mixing and set construction."""

    bpm: float = Field(gt=0, description="Beats per minute")
    bpm_stability: float = Field(ge=0.0, le=1.0, description="Tempo consistency (1.0 = rock solid)")
    key: str = Field(description="Musical key in Camelot notation (e.g., '8A')")
    key_confidence: float = Field(ge=0.0, le=1.0, description="Key detection confidence")
    mix_in_score: float = Field(ge=0.0, le=1.0, description="Intro mix-friendliness")
    mix_out_score: float = Field(ge=0.0, le=1.0, description="Outro mix-friendliness")
    frequency_weight: str = Field(description="Frequency profile: bass_heavy, bright, mid_focused, balanced")
    groove_type: str = Field(description="Rhythm pattern: four_on_floor, breakbeat, half_time, etc.")

    model_config = {"frozen": True}


class TrackStructure(BaseModel):
    """Track structure analysis with timestamps."""

    drops: list[float] = Field(default_factory=list, description="Drop timestamps in seconds")
    breakdowns: list[tuple[float, float]] = Field(
        default_factory=list, description="Breakdown segments (start, end)"
    )
    vocal_segments: list[tuple[float, float]] = Field(
        default_factory=list, description="Vocal segments (start, end)"
    )
    build_sections: list[tuple[float, float]] = Field(
        default_factory=list, description="Build-up sections (start, end)"
    )
    intro_end: Optional[float] = Field(None, description="End of intro in seconds")
    outro_start: Optional[float] = Field(None, description="Start of outro in seconds")

    model_config = {"frozen": True}


class AnalysisResult(BaseModel):
    """Complete analysis result for a track."""

    filename: str = Field(description="Source filename")
    duration_seconds: float = Field(gt=0, description="Track duration")
    sample_rate: int = Field(gt=0, description="Sample rate used for analysis")
    spotify_style: SpotifyStyleFeatures
    dj_metrics: DJMetrics
    structure: TrackStructure

    model_config = {"frozen": True}

    def to_dict(self) -> dict:
        """Convert to dictionary with proper serialization."""
        return self.model_dump()
