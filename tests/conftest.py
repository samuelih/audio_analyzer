"""Pytest fixtures for audio analyzer tests."""

import numpy as np
import pytest


@pytest.fixture
def sample_rate():
    """Standard sample rate for tests."""
    return 22050


@pytest.fixture
def sine_wave(sample_rate):
    """Generate a simple sine wave for testing."""
    duration = 5.0  # seconds
    frequency = 440  # Hz (A4)
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * frequency * t)
    return y.astype(np.float32)


@pytest.fixture
def complex_wave(sample_rate):
    """Generate a more complex waveform with multiple frequencies."""
    duration = 10.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

    # Mix of frequencies (simulating a chord)
    y = (
        0.3 * np.sin(2 * np.pi * 261.63 * t)  # C4
        + 0.25 * np.sin(2 * np.pi * 329.63 * t)  # E4
        + 0.2 * np.sin(2 * np.pi * 392.00 * t)  # G4
    )

    # Add some noise
    y += 0.05 * np.random.randn(len(y))

    return y.astype(np.float32)


@pytest.fixture
def rhythmic_wave(sample_rate):
    """Generate a rhythmic pattern for tempo testing."""
    duration = 10.0
    bpm = 120
    beat_interval = 60.0 / bpm
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

    y = np.zeros_like(t)

    # Add impulses at beat positions
    beat_times = np.arange(0, duration, beat_interval)
    for beat_time in beat_times:
        beat_sample = int(beat_time * sample_rate)
        if beat_sample < len(y) - 100:
            # Add a decaying impulse
            decay = np.exp(-np.linspace(0, 5, 100))
            y[beat_sample : beat_sample + 100] += 0.5 * decay

    # Add some base tone
    y += 0.1 * np.sin(2 * np.pi * 100 * t)

    return y.astype(np.float32)


@pytest.fixture
def silent_audio(sample_rate):
    """Generate silent audio."""
    duration = 3.0
    return np.zeros(int(sample_rate * duration), dtype=np.float32)


@pytest.fixture
def white_noise(sample_rate):
    """Generate white noise."""
    duration = 5.0
    return (0.3 * np.random.randn(int(sample_rate * duration))).astype(np.float32)
