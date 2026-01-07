"""Rhythm and tempo feature extraction."""

from dataclasses import dataclass
from typing import Optional, Tuple

import librosa
import numpy as np
from scipy import stats


@dataclass
class RhythmFeatures:
    """Rhythm characteristics of audio."""

    tempo: float  # BPM
    tempo_confidence: float  # 0-1
    beat_frames: np.ndarray  # Frame indices of beats
    beat_times: np.ndarray  # Beat times in seconds
    tempo_stability: float  # 0-1, higher = more stable
    tempo_std: float  # Standard deviation of local tempo
    onset_strength_mean: float
    onset_strength_std: float
    pulse_clarity: float  # How clear the beat is
    groove_type: str  # four_on_floor, breakbeat, etc.


def extract_rhythm(
    y: np.ndarray,
    sr: int,
    hop_length: int = 512,
    use_percussive: bool = True,
) -> RhythmFeatures:
    """
    Extract rhythm features from audio signal.

    Args:
        y: Audio signal
        sr: Sample rate
        hop_length: Hop length for analysis
        use_percussive: Use HPSS to isolate percussive component

    Returns:
        RhythmFeatures dataclass
    """
    # Optionally separate percussive component for cleaner beat tracking
    if use_percussive:
        _, y_perc = librosa.effects.hpss(y)
        y_rhythm = y_perc
    else:
        y_rhythm = y

    # Onset strength envelope
    onset_env = librosa.onset.onset_strength(y=y_rhythm, sr=sr, hop_length=hop_length)

    # Global tempo estimation
    tempo_array = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
    tempo = float(tempo_array[0]) if isinstance(tempo_array, np.ndarray) else float(tempo_array)

    # Beat tracking
    tempo_detected, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        start_bpm=tempo,
        tightness=100,
    )

    # Convert beat frames to times
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)

    # Analyze tempo stability
    tempo_stability, tempo_std = analyze_tempo_stability(onset_env, sr, hop_length)

    # Compute tempo confidence from beat strength
    tempo_confidence = compute_tempo_confidence(onset_env, beat_frames)

    # Pulse clarity (how prominent the beat is)
    pulse_clarity = compute_pulse_clarity(onset_env, sr, hop_length)

    # Classify groove type
    groove_type = classify_groove(y_rhythm, sr, beat_frames, hop_length)

    return RhythmFeatures(
        tempo=tempo,
        tempo_confidence=tempo_confidence,
        beat_frames=beat_frames,
        beat_times=beat_times,
        tempo_stability=tempo_stability,
        tempo_std=tempo_std,
        onset_strength_mean=float(np.mean(onset_env)),
        onset_strength_std=float(np.std(onset_env)),
        pulse_clarity=pulse_clarity,
        groove_type=groove_type,
    )


def analyze_tempo_stability(
    onset_env: np.ndarray,
    sr: int,
    hop_length: int = 512,
) -> Tuple[float, float]:
    """
    Analyze how stable the tempo is throughout the track.

    Args:
        onset_env: Onset strength envelope
        sr: Sample rate
        hop_length: Hop length

    Returns:
        Tuple of (stability_score 0-1, tempo_std)
    """
    # Get local tempo estimates using tempogram
    try:
        # Compute tempogram
        tempogram = librosa.feature.tempogram(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop_length,
        )

        # Find dominant tempo at each frame
        tempo_estimates = []
        bpm_axis = librosa.tempo_frequencies(tempogram.shape[0], sr=sr, hop_length=hop_length)

        for frame in range(tempogram.shape[1]):
            frame_tempogram = tempogram[:, frame]
            # Find peak in reasonable BPM range (60-200)
            valid_range = (bpm_axis >= 60) & (bpm_axis <= 200)
            if np.any(valid_range):
                valid_tempogram = frame_tempogram.copy()
                valid_tempogram[~valid_range] = 0
                peak_idx = np.argmax(valid_tempogram)
                if valid_tempogram[peak_idx] > 0:
                    tempo_estimates.append(bpm_axis[peak_idx])

        if len(tempo_estimates) < 2:
            return 1.0, 0.0

        tempo_estimates = np.array(tempo_estimates)
        mean_tempo = np.mean(tempo_estimates)
        tempo_std = float(np.std(tempo_estimates))

        # Stability is inverse of coefficient of variation
        if mean_tempo > 0:
            cv = tempo_std / mean_tempo
            stability = float(1.0 / (1.0 + cv * 10))  # Scale for 0-1 range
        else:
            stability = 0.0

        return min(1.0, max(0.0, stability)), tempo_std

    except Exception:
        # Fallback if tempogram analysis fails
        return 0.5, 0.0


def compute_tempo_confidence(onset_env: np.ndarray, beat_frames: np.ndarray) -> float:
    """
    Compute confidence in tempo detection based on beat alignment.

    Args:
        onset_env: Onset strength envelope
        beat_frames: Detected beat frame indices

    Returns:
        Confidence score 0-1
    """
    if len(beat_frames) < 2:
        return 0.0

    # Check onset strength at beat positions
    valid_frames = beat_frames[beat_frames < len(onset_env)]
    if len(valid_frames) == 0:
        return 0.0

    beat_strengths = onset_env[valid_frames]
    mean_beat_strength = np.mean(beat_strengths)
    mean_overall_strength = np.mean(onset_env)

    if mean_overall_strength > 0:
        # Ratio of beat strength to overall strength
        ratio = mean_beat_strength / mean_overall_strength
        confidence = min(1.0, ratio / 2.0)  # Normalize
    else:
        confidence = 0.0

    # Also factor in beat regularity
    if len(beat_frames) > 2:
        intervals = np.diff(beat_frames)
        interval_cv = np.std(intervals) / np.mean(intervals) if np.mean(intervals) > 0 else 1.0
        regularity = 1.0 / (1.0 + interval_cv)
        confidence = (confidence + regularity) / 2

    return float(min(1.0, max(0.0, confidence)))


def compute_pulse_clarity(onset_env: np.ndarray, sr: int, hop_length: int) -> float:
    """
    Compute how clear/prominent the pulse is.

    Args:
        onset_env: Onset strength envelope
        sr: Sample rate
        hop_length: Hop length

    Returns:
        Pulse clarity 0-1
    """
    # Use tempogram to find pulse clarity
    try:
        tempogram = librosa.feature.tempogram(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop_length,
        )

        # Peak prominence in tempogram indicates pulse clarity
        mean_tempogram = np.mean(tempogram, axis=1)
        if np.max(mean_tempogram) > 0:
            # Ratio of max to mean indicates how clear the dominant tempo is
            clarity = np.max(mean_tempogram) / np.mean(mean_tempogram)
            return float(min(1.0, clarity / 10.0))  # Normalize to 0-1

    except Exception:
        pass

    return 0.5


def classify_groove(
    y: np.ndarray,
    sr: int,
    beat_frames: np.ndarray,
    hop_length: int = 512,
) -> str:
    """
    Classify the rhythmic groove pattern.

    Args:
        y: Audio signal (preferably percussive)
        sr: Sample rate
        beat_frames: Beat frame positions
        hop_length: Hop length

    Returns:
        Groove classification string
    """
    if len(beat_frames) < 8:
        return "unknown"

    # Analyze onset patterns between beats
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=hop_length)

    if len(onset_frames) < 4:
        return "sparse"

    # Calculate onsets per beat
    beat_intervals = []
    for i in range(len(beat_frames) - 1):
        start = beat_frames[i]
        end = beat_frames[i + 1]
        onsets_in_interval = np.sum((onset_frames >= start) & (onset_frames < end))
        beat_intervals.append(onsets_in_interval)

    if not beat_intervals:
        return "unknown"

    mean_onsets = np.mean(beat_intervals)
    onset_variance = np.var(beat_intervals)

    # Analyze beat positions
    beat_times_rel = beat_frames / (sr / hop_length)

    # Four-on-the-floor: very regular, ~1 strong onset per beat
    if mean_onsets < 2.5 and onset_variance < 1.0:
        return "four_on_floor"

    # Breakbeat: irregular, syncopated
    if onset_variance > 2.0:
        return "breakbeat"

    # Half-time: sparse, emphasis on beats 1 and 3
    if mean_onsets < 1.5:
        return "half_time"

    # Busy/complex rhythm
    if mean_onsets > 4:
        return "complex"

    # Check for shuffle (swung timing)
    # This would require more sophisticated analysis
    # For now, classify as syncopated if moderately irregular
    if onset_variance > 1.0:
        return "syncopated"

    return "straight"
