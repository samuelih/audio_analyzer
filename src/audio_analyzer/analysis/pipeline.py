"""Main analysis pipeline orchestrating all feature extraction."""

from pathlib import Path
from typing import Callable, Optional, List
import warnings

import numpy as np

from audio_analyzer.core.loader import load_audio, get_duration, validate_audio, get_file_hash
from audio_analyzer.core.cache import FeatureCache
from audio_analyzer.features.spectral import extract_spectral, SpectralFeatures
from audio_analyzer.features.rhythm import extract_rhythm, RhythmFeatures
from audio_analyzer.features.energy import extract_energy, EnergyFeatures
from audio_analyzer.features.harmonic import extract_harmonic, HarmonicFeatures
from audio_analyzer.features.structure import extract_structure, StructureFeatures
from audio_analyzer.features.vocal import extract_vocal, VocalFeatures
from audio_analyzer.classifiers.spotify_style import compute_all_spotify_features
from audio_analyzer.classifiers.dj_metrics import compute_all_dj_metrics
from audio_analyzer.models import (
    AnalysisResult,
    SpotifyStyleFeatures,
    DJMetrics,
    TrackStructure,
)


class AudioAnalyzer:
    """
    Main audio analysis pipeline.

    Orchestrates feature extraction and classification for audio files.
    """

    def __init__(
        self,
        sample_rate: int = 22050,
        hop_length: int = 512,
        use_cache: bool = True,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize the audio analyzer.

        Args:
            sample_rate: Target sample rate for analysis
            hop_length: Hop length for frame-based analysis
            use_cache: Whether to cache computed features
            cache_dir: Custom cache directory
        """
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.cache = FeatureCache(cache_dir=cache_dir, enabled=use_cache)

    def analyze(
        self,
        filepath: str | Path,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> AnalysisResult:
        """
        Perform full analysis on an audio file.

        Args:
            filepath: Path to audio file
            progress_callback: Optional callback(stage_name, progress 0-1)

        Returns:
            Complete AnalysisResult

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format not supported
        """
        filepath = Path(filepath)

        if not validate_audio(filepath):
            if not filepath.exists():
                raise FileNotFoundError(f"File not found: {filepath}")
            raise ValueError(f"Unsupported audio format: {filepath.suffix}")

        def report(stage: str, progress: float):
            if progress_callback:
                progress_callback(stage, progress)

        report("Loading audio", 0.0)

        # Load audio
        y, sr = load_audio(filepath, sr=self.sample_rate, mono=True)
        duration = len(y) / sr

        report("Extracting spectral features", 0.1)

        # Suppress librosa warnings during analysis
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # Extract all features
            spectral = extract_spectral(y, sr, hop_length=self.hop_length)

            report("Extracting rhythm features", 0.25)
            rhythm = extract_rhythm(y, sr, hop_length=self.hop_length)

            report("Extracting energy features", 0.4)
            energy = extract_energy(y, sr, hop_length=self.hop_length)

            report("Extracting harmonic features", 0.5)
            harmonic = extract_harmonic(y, sr)

            report("Detecting structure", 0.6)
            structure = extract_structure(y, sr, hop_length=self.hop_length)

            report("Detecting vocals", 0.7)
            vocal = extract_vocal(y, sr, hop_length=self.hop_length)

            report("Computing Spotify features", 0.8)
            spotify_features = compute_all_spotify_features(
                spectral, rhythm, energy, harmonic, vocal
            )

            report("Computing DJ metrics", 0.9)
            dj_metrics = compute_all_dj_metrics(
                y, sr, spectral, rhythm, harmonic, structure, energy
            )

        report("Finalizing", 1.0)

        # Build track structure
        track_structure = TrackStructure(
            drops=structure.drops,
            breakdowns=structure.breakdowns,
            vocal_segments=vocal.vocal_segments,
            build_sections=structure.builds,
            intro_end=structure.intro_end,
            outro_start=structure.outro_start,
        )

        return AnalysisResult(
            filename=filepath.name,
            duration_seconds=duration,
            sample_rate=sr,
            spotify_style=spotify_features,
            dj_metrics=dj_metrics,
            structure=track_structure,
        )

    def analyze_batch(
        self,
        filepaths: List[str | Path],
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
        continue_on_error: bool = True,
    ) -> List[AnalysisResult]:
        """
        Analyze multiple audio files.

        Args:
            filepaths: List of paths to audio files
            progress_callback: Optional callback(filename, current, total)
            continue_on_error: Continue processing if a file fails

        Returns:
            List of AnalysisResult (may be shorter than input if errors occurred)
        """
        results = []
        total = len(filepaths)

        for i, filepath in enumerate(filepaths):
            filepath = Path(filepath)

            if progress_callback:
                progress_callback(filepath.name, i, total)

            try:
                result = self.analyze(filepath)
                results.append(result)
            except Exception as e:
                if continue_on_error:
                    print(f"Error analyzing {filepath}: {e}")
                else:
                    raise

        if progress_callback:
            progress_callback("Complete", total, total)

        return results

    def clear_cache(self) -> int:
        """
        Clear the feature cache.

        Returns:
            Number of cache entries cleared
        """
        return self.cache.clear()


def quick_analyze(filepath: str | Path) -> AnalysisResult:
    """
    Quick analysis using default settings.

    Args:
        filepath: Path to audio file

    Returns:
        AnalysisResult
    """
    analyzer = AudioAnalyzer(use_cache=False)
    return analyzer.analyze(filepath)
