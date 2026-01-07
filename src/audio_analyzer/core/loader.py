"""Audio file loading and preprocessing utilities."""

import hashlib
from pathlib import Path
from typing import Optional, Tuple

import librosa
import numpy as np


SUPPORTED_FORMATS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".wma"}
DEFAULT_SR = 22050


def validate_audio(filepath: str | Path) -> bool:
    """
    Check if the file exists and is a supported audio format.

    Args:
        filepath: Path to audio file

    Returns:
        True if file is valid and supported
    """
    path = Path(filepath)
    if not path.exists():
        return False
    if not path.is_file():
        return False
    return path.suffix.lower() in SUPPORTED_FORMATS


def get_file_hash(filepath: str | Path) -> str:
    """
    Compute MD5 hash of file for cache keying.

    Args:
        filepath: Path to audio file

    Returns:
        MD5 hash string
    """
    path = Path(filepath)
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        # Read in chunks to handle large files
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_audio(
    filepath: str | Path,
    sr: int = DEFAULT_SR,
    mono: bool = True,
    duration: Optional[float] = None,
    offset: float = 0.0,
) -> Tuple[np.ndarray, int]:
    """
    Load audio file and return signal with sample rate.

    Args:
        filepath: Path to audio file
        sr: Target sample rate (default 22050)
        mono: Convert to mono (default True)
        duration: Max duration to load in seconds (None = full file)
        offset: Start time offset in seconds

    Returns:
        Tuple of (audio signal as numpy array, sample rate)

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format not supported
    """
    path = Path(filepath)

    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {filepath}")

    if not validate_audio(path):
        raise ValueError(f"Unsupported audio format: {path.suffix}")

    y, sr_out = librosa.load(
        path,
        sr=sr,
        mono=mono,
        duration=duration,
        offset=offset,
    )

    return y, sr_out


def get_duration(filepath: str | Path) -> float:
    """
    Get audio file duration without loading full file.

    Args:
        filepath: Path to audio file

    Returns:
        Duration in seconds
    """
    return librosa.get_duration(path=filepath)


def segment_audio(
    y: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: Optional[float] = None,
) -> np.ndarray:
    """
    Extract a segment from audio signal.

    Args:
        y: Audio signal
        sr: Sample rate
        start_sec: Start time in seconds (negative for offset from end)
        end_sec: End time in seconds (None = end of signal)

    Returns:
        Segmented audio signal
    """
    total_duration = len(y) / sr

    # Handle negative start (offset from end)
    if start_sec < 0:
        start_sec = max(0, total_duration + start_sec)

    start_sample = int(start_sec * sr)

    if end_sec is None:
        end_sample = len(y)
    else:
        if end_sec < 0:
            end_sec = total_duration + end_sec
        end_sample = int(end_sec * sr)

    # Clamp to valid range
    start_sample = max(0, min(start_sample, len(y)))
    end_sample = max(start_sample, min(end_sample, len(y)))

    return y[start_sample:end_sample]


def normalize_audio(y: np.ndarray) -> np.ndarray:
    """
    Normalize audio to [-1, 1] range.

    Args:
        y: Audio signal

    Returns:
        Normalized audio signal
    """
    max_val = np.max(np.abs(y))
    if max_val > 0:
        return y / max_val
    return y


def separate_hpss(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Separate audio into harmonic and percussive components.

    Args:
        y: Audio signal

    Returns:
        Tuple of (harmonic signal, percussive signal)
    """
    return librosa.effects.hpss(y)
