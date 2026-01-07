"""Harmonic and key detection feature extraction."""

from dataclasses import dataclass
from typing import Tuple

import librosa
import numpy as np


@dataclass
class HarmonicFeatures:
    """Harmonic characteristics of audio."""

    key: str  # e.g., "C", "F#"
    mode: str  # "major" or "minor"
    key_name: str  # e.g., "C major", "F# minor"
    key_camelot: str  # e.g., "8B", "2A"
    key_confidence: float  # 0-1
    chroma_mean: np.ndarray  # 12-element pitch class distribution


# Krumhansl-Schmuckler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Pitch class names
PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Camelot wheel mapping
CAMELOT_MAP = {
    ("C", "major"): "8B",
    ("A", "minor"): "8A",
    ("G", "major"): "9B",
    ("E", "minor"): "9A",
    ("D", "major"): "10B",
    ("B", "minor"): "10A",
    ("A", "major"): "11B",
    ("F#", "minor"): "11A",
    ("E", "major"): "12B",
    ("C#", "minor"): "12A",
    ("B", "major"): "1B",
    ("G#", "minor"): "1A",
    ("F#", "major"): "2B",
    ("D#", "minor"): "2A",
    ("C#", "major"): "3B",
    ("A#", "minor"): "3A",
    ("G#", "major"): "4B",
    ("F", "minor"): "4A",
    ("D#", "major"): "5B",
    ("C", "minor"): "5A",
    ("A#", "major"): "6B",
    ("G", "minor"): "6A",
    ("F", "major"): "7B",
    ("D", "minor"): "7A",
}

# Enharmonic equivalents for lookup
ENHARMONIC = {
    "Db": "C#",
    "Eb": "D#",
    "Gb": "F#",
    "Ab": "G#",
    "Bb": "A#",
}


def extract_harmonic(
    y: np.ndarray,
    sr: int,
    use_harmonic: bool = True,
) -> HarmonicFeatures:
    """
    Extract harmonic features including key detection.

    Args:
        y: Audio signal
        sr: Sample rate
        use_harmonic: Use HPSS to isolate harmonic component

    Returns:
        HarmonicFeatures dataclass
    """
    # Optionally use harmonic component for cleaner key detection
    if use_harmonic:
        y_harm, _ = librosa.effects.hpss(y)
        y_analyze = y_harm
    else:
        y_analyze = y

    # Compute chromagram using CQT (better for key detection)
    chroma = librosa.feature.chroma_cqt(y=y_analyze, sr=sr)

    # Average across time
    chroma_mean = np.mean(chroma, axis=1)

    # Detect key
    key, mode, confidence = detect_key(chroma_mean)

    # Map to Camelot
    key_camelot = to_camelot(key, mode)

    return HarmonicFeatures(
        key=key,
        mode=mode,
        key_name=f"{key} {mode}",
        key_camelot=key_camelot,
        key_confidence=confidence,
        chroma_mean=chroma_mean,
    )


def detect_key(chroma: np.ndarray) -> Tuple[str, str, float]:
    """
    Detect musical key using Krumhansl-Schmuckler algorithm.

    Args:
        chroma: 12-element chroma vector (mean across time)

    Returns:
        Tuple of (key name, mode, confidence)
    """
    # Normalize chroma
    chroma_norm = chroma / (np.sum(chroma) + 1e-10)

    major_corrs = []
    minor_corrs = []

    # Test all 12 key roots
    for shift in range(12):
        # Rotate profile to match key root
        major_shifted = np.roll(MAJOR_PROFILE, shift)
        minor_shifted = np.roll(MINOR_PROFILE, shift)

        # Normalize profiles
        major_norm = major_shifted / np.sum(major_shifted)
        minor_norm = minor_shifted / np.sum(minor_shifted)

        # Compute correlation
        major_corr = np.corrcoef(chroma_norm, major_norm)[0, 1]
        minor_corr = np.corrcoef(chroma_norm, minor_norm)[0, 1]

        major_corrs.append(major_corr)
        minor_corrs.append(minor_corr)

    # Find best match
    major_best_idx = np.argmax(major_corrs)
    minor_best_idx = np.argmax(minor_corrs)

    major_best_corr = major_corrs[major_best_idx]
    minor_best_corr = minor_corrs[minor_best_idx]

    if major_best_corr > minor_best_corr:
        key = PITCH_NAMES[major_best_idx]
        mode = "major"
        confidence = float(major_best_corr)
    else:
        key = PITCH_NAMES[minor_best_idx]
        mode = "minor"
        confidence = float(minor_best_corr)

    # Normalize confidence to 0-1 range (correlation can be -1 to 1)
    confidence = (confidence + 1) / 2

    return key, mode, confidence


def to_camelot(key: str, mode: str) -> str:
    """
    Convert key to Camelot wheel notation.

    Args:
        key: Key name (e.g., "C", "F#")
        mode: "major" or "minor"

    Returns:
        Camelot notation (e.g., "8B", "11A")
    """
    # Handle enharmonic equivalents
    if key in ENHARMONIC:
        key = ENHARMONIC[key]

    camelot = CAMELOT_MAP.get((key, mode))
    if camelot:
        return camelot

    # Fallback for any edge cases
    return "??"


def camelot_compatible(key1: str, key2: str) -> bool:
    """
    Check if two Camelot keys are compatible for harmonic mixing.

    Compatible keys:
    - Same key
    - Same number, different letter (e.g., 8A and 8B)
    - Adjacent numbers, same letter (e.g., 8A and 7A, 8A and 9A)

    Args:
        key1: First Camelot key
        key2: Second Camelot key

    Returns:
        True if compatible
    """
    if key1 == key2:
        return True

    if len(key1) < 2 or len(key2) < 2:
        return False

    try:
        num1 = int(key1[:-1])
        letter1 = key1[-1]
        num2 = int(key2[:-1])
        letter2 = key2[-1]

        # Same number, different letter
        if num1 == num2:
            return True

        # Adjacent numbers (with wraparound), same letter
        if letter1 == letter2:
            diff = abs(num1 - num2)
            if diff == 1 or diff == 11:  # 11 = wraparound (1 and 12)
                return True

    except (ValueError, IndexError):
        pass

    return False


def get_compatible_keys(camelot_key: str) -> list[str]:
    """
    Get all compatible Camelot keys for mixing.

    Args:
        camelot_key: Camelot notation key

    Returns:
        List of compatible keys
    """
    if len(camelot_key) < 2:
        return [camelot_key]

    try:
        num = int(camelot_key[:-1])
        letter = camelot_key[-1]

        compatible = [camelot_key]

        # Parallel key (same number, different letter)
        other_letter = "A" if letter == "B" else "B"
        compatible.append(f"{num}{other_letter}")

        # Adjacent keys (same letter)
        prev_num = 12 if num == 1 else num - 1
        next_num = 1 if num == 12 else num + 1
        compatible.append(f"{prev_num}{letter}")
        compatible.append(f"{next_num}{letter}")

        return compatible

    except (ValueError, IndexError):
        return [camelot_key]
