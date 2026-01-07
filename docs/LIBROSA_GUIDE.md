# Librosa Reference Guide

## Overview

librosa is a Python library for audio and music signal analysis. Version 0.11.0 is the current stable release.

```bash
pip install librosa
```

**Core Dependencies**: numpy, scipy, scikit-learn, soundfile, audioread

---

## Audio Loading

### Basic Loading

```python
import librosa

# Load audio file (default: mono, 22050 Hz)
y, sr = librosa.load('track.mp3')

# Load with specific sample rate
y, sr = librosa.load('track.mp3', sr=44100)

# Load stereo
y, sr = librosa.load('track.mp3', mono=False)

# Load specific duration (first 30 seconds)
y, sr = librosa.load('track.mp3', duration=30.0)

# Load with offset (skip first 60 seconds)
y, sr = librosa.load('track.mp3', offset=60.0)
```

### Understanding the Output

```python
# y: numpy array of amplitude values, shape (n_samples,) for mono
# sr: sample rate in Hz

duration_seconds = len(y) / sr
```

### Supported Formats
- MP3, WAV, FLAC, OGG, M4A (via audioread/soundfile)

---

## Core Concepts

### Frames vs Samples

```python
hop_length = 512  # samples between frames (default)
n_fft = 2048      # FFT window size (default)

# Samples → Frames
frame_idx = librosa.samples_to_frames(sample_idx, hop_length=hop_length)

# Frames → Time (seconds)
times = librosa.frames_to_time(frames, sr=sr, hop_length=hop_length)

# Time → Frames
frames = librosa.time_to_frames(times, sr=sr, hop_length=hop_length)

# Samples → Time
times = librosa.samples_to_time(samples, sr=sr)
```

### STFT (Short-Time Fourier Transform)

```python
# Compute STFT
D = librosa.stft(y, n_fft=2048, hop_length=512)

# D is complex: shape (1 + n_fft/2, n_frames)
# Magnitude spectrogram
S = np.abs(D)

# Power spectrogram
S_power = np.abs(D) ** 2

# Phase
phase = np.angle(D)

# Convert to dB scale
S_db = librosa.amplitude_to_db(S, ref=np.max)
```

---

## Spectral Features

### Mel Spectrogram

```python
# Compute mel spectrogram
S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)

# Convert to dB
S_db = librosa.power_to_db(S, ref=np.max)

# Shape: (n_mels, n_frames)
```

### MFCCs (Mel-Frequency Cepstral Coefficients)

```python
# Extract MFCCs
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

# Shape: (n_mfcc, n_frames)

# Compute delta (first derivative)
mfcc_delta = librosa.feature.delta(mfcc)

# Compute delta-delta (second derivative)
mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
```

### Spectral Centroid

```python
# "Brightness" of sound - weighted mean of frequencies
cent = librosa.feature.spectral_centroid(y=y, sr=sr)

# Shape: (1, n_frames)
# Higher values = brighter sound
```

### Spectral Bandwidth

```python
# Spread of frequencies around centroid
bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
```

### Spectral Rolloff

```python
# Frequency below which 85% of energy lies (default)
rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)

# Useful for distinguishing harmonic vs noisy sounds
```

### Spectral Contrast

```python
# Difference between peaks and valleys in each frequency band
contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)

# Shape: (n_bands + 1, n_frames)
```

### Spectral Flatness

```python
# Measure of "noisiness" vs "tonality"
flatness = librosa.feature.spectral_flatness(y=y)

# Range: 0 (pure tone) to 1 (white noise)
```

### Zero-Crossing Rate

```python
# How often signal crosses zero
zcr = librosa.feature.zero_crossing_rate(y)

# Higher values = noisier/more percussive
```

### RMS Energy

```python
# Root-mean-square energy per frame
rms = librosa.feature.rms(y=y)

# Shape: (1, n_frames)
# Good for energy envelope / loudness curve
```

---

## Chroma Features (Pitch Class)

### Chroma STFT

```python
# 12-bin pitch class energy
chroma = librosa.feature.chroma_stft(y=y, sr=sr)

# Shape: (12, n_frames)
# Rows: C, C#, D, D#, E, F, F#, G, G#, A, A#, B
```

### Chroma CQT (Constant-Q)

```python
# Often more accurate for key detection
chroma_cqt = librosa.feature.chroma_cqt(y=y, sr=sr)
```

### Chroma CENS (Energy Normalized)

```python
# More robust to dynamics, good for similarity
chroma_cens = librosa.feature.chroma_cens(y=y, sr=sr)
```

### Key Detection Pattern

```python
# Krumhansl-Schmuckler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                          2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                          2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

def detect_key(y, sr):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_avg = np.mean(chroma, axis=1)

    # Correlate with each key
    major_corrs = []
    minor_corrs = []

    for shift in range(12):
        major_corrs.append(np.corrcoef(
            np.roll(MAJOR_PROFILE, shift), chroma_avg)[0, 1])
        minor_corrs.append(np.corrcoef(
            np.roll(MINOR_PROFILE, shift), chroma_avg)[0, 1])

    # Find best match
    major_best = np.argmax(major_corrs)
    minor_best = np.argmax(minor_corrs)

    if major_corrs[major_best] > minor_corrs[minor_best]:
        return PITCH_NAMES[major_best], 'major', major_corrs[major_best]
    else:
        return PITCH_NAMES[minor_best], 'minor', minor_corrs[minor_best]

PITCH_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F',
               'F#', 'G', 'G#', 'A', 'A#', 'B']
```

---

## Rhythm & Beat Analysis

### Tempo Estimation

```python
# Global tempo estimate
tempo = librosa.feature.tempo(y=y, sr=sr)
# Returns array, e.g., [128.0]

# With prior distribution (if you expect ~128 BPM)
tempo = librosa.feature.tempo(y=y, sr=sr, prior=scipy.stats.norm(128, 8))
```

### Beat Tracking

```python
# Get tempo and beat frame positions
tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)

# Convert to times
beat_times = librosa.frames_to_time(beat_frames, sr=sr)

# Get tempo without constraining to single value (for stability analysis)
tempo_curve = librosa.feature.tempo(y=y, sr=sr, aggregate=None)
```

### Beat Tracking Parameters

```python
tempo, beats = librosa.beat.beat_track(
    y=y,
    sr=sr,
    start_bpm=120,      # Initial tempo guess
    tightness=100,      # Higher = stricter tempo adherence
    trim=True,          # Remove weak leading/trailing beats
    units='frames'      # or 'time', 'samples'
)
```

### Onset Detection

```python
# Detect onset events (note attacks)
onset_frames = librosa.onset.onset_detect(y=y, sr=sr)
onset_times = librosa.frames_to_time(onset_frames, sr=sr)

# Get onset strength envelope
onset_env = librosa.onset.onset_strength(y=y, sr=sr)
```

### Tempogram

```python
# Local tempo estimation over time
tempogram = librosa.feature.tempogram(y=y, sr=sr)

# Fourier tempogram (frequency-domain)
ftgram = librosa.feature.fourier_tempogram(y=y, sr=sr)
```

---

## Harmonic-Percussive Separation

### Basic HPSS

```python
# Separate into harmonic and percussive components
y_harmonic, y_percussive = librosa.effects.hpss(y)

# Get spectrograms instead
D = librosa.stft(y)
H, P = librosa.decompose.hpss(D)
```

### Use Cases

```python
# Better beat tracking (use percussive)
tempo, beats = librosa.beat.beat_track(y=y_percussive, sr=sr)

# Better chroma/key detection (use harmonic)
chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr)
```

---

## Effects & Transformations

### Time Stretching

```python
# Slow down by 50%
y_slow = librosa.effects.time_stretch(y, rate=0.5)

# Speed up by 25%
y_fast = librosa.effects.time_stretch(y, rate=1.25)
```

### Pitch Shifting

```python
# Shift up by 4 semitones
y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=4)

# Shift down by 2 semitones
y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=-2)
```

### Trim Silence

```python
# Remove leading/trailing silence
y_trimmed, index = librosa.effects.trim(y, top_db=20)
```

---

## Utility Functions

### Feature Synchronization

```python
# Synchronize features to beat frames
beat_chroma = librosa.util.sync(chroma, beat_frames, aggregate=np.median)
beat_mfcc = librosa.util.sync(mfcc, beat_frames, aggregate=np.mean)
```

### Normalization

```python
# Normalize to [-1, 1] range
y_norm = librosa.util.normalize(y)

# Normalize spectrogram columns
S_norm = librosa.util.normalize(S, axis=0)
```

### Padding

```python
# Pad signal to specific length
y_padded = librosa.util.fix_length(y, size=target_length)
```

---

## Common Patterns for DJ Analysis

### Full Feature Extraction Pipeline

```python
def extract_all_features(filepath):
    # Load
    y, sr = librosa.load(filepath, sr=22050)

    # Separate
    y_harm, y_perc = librosa.effects.hpss(y)

    # Spectral
    features = {
        'spectral_centroid': np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
        'spectral_bandwidth': np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
        'spectral_rolloff': np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)),
        'spectral_flatness': np.mean(librosa.feature.spectral_flatness(y=y)),
        'zero_crossing_rate': np.mean(librosa.feature.zero_crossing_rate(y)),
        'rms_mean': np.mean(librosa.feature.rms(y=y)),
        'rms_std': np.std(librosa.feature.rms(y=y)),
    }

    # Rhythm
    tempo, beats = librosa.beat.beat_track(y=y_perc, sr=sr)
    features['tempo'] = tempo[0] if isinstance(tempo, np.ndarray) else tempo
    features['beat_count'] = len(beats)

    # Tonal (from harmonic)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
    features['chroma_mean'] = np.mean(chroma, axis=1)

    return features
```

### Segment Analysis

```python
def analyze_segment(y, sr, start_sec, end_sec):
    """Analyze a specific time segment."""
    start_sample = int(start_sec * sr)
    end_sample = int(end_sec * sr)
    segment = y[start_sample:end_sample]

    return {
        'rms': np.mean(librosa.feature.rms(y=segment)),
        'spectral_complexity': np.mean(librosa.feature.spectral_flatness(y=segment)),
        'onset_strength': np.mean(librosa.onset.onset_strength(y=segment, sr=sr)),
    }

# Analyze intro (first 30 seconds)
intro_features = analyze_segment(y, sr, 0, 30)

# Analyze outro (last 30 seconds)
duration = len(y) / sr
outro_features = analyze_segment(y, sr, duration - 30, duration)
```

### Energy Curve for Structure Detection

```python
def get_energy_curve(y, sr, hop_length=512):
    """Get smoothed energy envelope for structure analysis."""
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    # Smooth with moving average
    window = 43  # ~1 second at default settings
    rms_smooth = np.convolve(rms, np.ones(window)/window, mode='same')

    return times, rms_smooth
```

### Tempo Stability Analysis

```python
def analyze_tempo_stability(y, sr):
    """Measure how stable the tempo is throughout the track."""
    # Get local tempo estimates
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo_curve = librosa.feature.tempo(
        onset_envelope=onset_env, sr=sr, aggregate=None
    )

    mean_tempo = np.mean(tempo_curve)
    tempo_std = np.std(tempo_curve)
    stability = 1.0 / (1.0 + tempo_std / mean_tempo)

    return {
        'mean_tempo': mean_tempo,
        'tempo_std': tempo_std,
        'stability_score': stability,  # 0-1, higher = more stable
    }
```

---

## Performance Tips

1. **Reuse STFT**: Many features can be computed from the same STFT
   ```python
   D = librosa.stft(y)
   S = np.abs(D)
   cent = librosa.feature.spectral_centroid(S=S)
   rolloff = librosa.feature.spectral_rolloff(S=S)
   ```

2. **Use appropriate sample rate**: 22050 Hz is sufficient for most features; higher rates increase computation without benefit

3. **Cache intermediate results**: Store mel spectrograms if computing multiple mel-based features

4. **Process in chunks**: For very long files, process in overlapping segments

5. **Use `hop_length` consistently**: Mismatched hop lengths cause frame alignment issues

---

## Version Notes (0.11.0)

- `librosa.feature.tempo()` replaces deprecated `librosa.beat.tempo()`
- `aggregate` parameter controls per-frame vs global tempo estimation
- Default `n_fft=2048`, `hop_length=512` for most functions
- Sample rate defaults to 22050 Hz on load
