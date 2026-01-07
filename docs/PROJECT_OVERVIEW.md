# DJ Audio Analyzer - Project Overview

## Vision

A Python-based audio analysis tool that extracts DJ-relevant audio features from music files, providing metrics similar to Spotify's Audio Features API but with additional DJ-specific insights for mixing and set construction.

## Problem Statement

DJs need to understand track characteristics beyond basic BPM and key:
- **Tempo stability**: Will this track drift during a long mix?
- **Mix compatibility**: Does the intro/outro have clean mix points?
- **Energy profile**: Where are the drops, builds, and breakdowns?
- **Frequency balance**: Will two tracks clash in the low-end?
- **Harmonic content**: Is this compatible with my current key?

Current tools either lack these insights or require expensive proprietary software.

## Core Features

### Spotify-Style Metrics (0.0 - 1.0 scale)

| Metric | Description | Primary Signals |
|--------|-------------|-----------------|
| **Energy** | Perceived intensity and activity | RMS, dynamic range, onset rate, spectral entropy |
| **Danceability** | Suitability for dancing | Beat strength, tempo stability, rhythm regularity |
| **Acousticness** | Confidence track is acoustic | Spectral flatness, harmonic ratio, timbre features |
| **Instrumentalness** | Confidence no vocals present | Vocal band energy, spectral variance in vocal range |
| **Valence** | Musical positiveness | Mode (major/minor), tempo, harmonic brightness |
| **Liveness** | Presence of audience | Crowd noise signatures, reverb characteristics |

### DJ-Specific Metrics

| Metric | Description | Use Case |
|--------|-------------|----------|
| **Tempo Stability** | BPM variance over time | Predicting sync drift |
| **Mix-In Score** | Intro cleanness (0-1) | Finding easy blend points |
| **Mix-Out Score** | Outro cleanness (0-1) | Finding easy blend points |
| **Drop Timestamps** | List of drop locations | Set energy planning |
| **Breakdown Map** | Low-energy segment locations | Transition planning |
| **Build Intensity** | Energy ramp quality | Set construction |
| **Frequency Weight** | Sub-bass vs high emphasis | EQ clash prevention |
| **Groove Type** | Rhythmic pattern classification | Style matching |
| **Key (Camelot)** | Musical key in DJ notation | Harmonic mixing |
| **Vocal Segments** | Timestamps of vocal content | Avoiding vocal clashes |

## Target Users

1. **Club DJs**: Quick track assessment for live mixing
2. **Radio DJs**: Playlist construction and flow planning
3. **Music Producers**: Reference track analysis
4. **Music Curators**: Automated playlist organization

## Technical Stack

- **Python 3.10+**: Primary language
- **librosa**: Core audio analysis (feature extraction, beat tracking)
- **numpy/scipy**: Numerical operations and signal processing
- **scikit-learn**: Classification models for derived metrics
- **spleeter** (optional): Vocal separation for vocal detection
- **click**: CLI interface
- **pydantic**: Data validation and serialization

## Output Formats

```json
{
  "filename": "track.mp3",
  "duration_seconds": 342.5,
  "spotify_style": {
    "energy": 0.82,
    "danceability": 0.75,
    "acousticness": 0.03,
    "instrumentalness": 0.65,
    "valence": 0.58,
    "liveness": 0.12
  },
  "dj_metrics": {
    "bpm": 128.0,
    "bpm_stability": 0.97,
    "key": "8A",
    "key_confidence": 0.85,
    "mix_in_score": 0.90,
    "mix_out_score": 0.85,
    "frequency_weight": "bass_heavy",
    "groove_type": "four_on_floor"
  },
  "structure": {
    "drops": [64.2, 192.5],
    "breakdowns": [[96.0, 128.0], [224.0, 256.0]],
    "vocal_segments": [[32.0, 64.0], [160.0, 192.0]],
    "build_sections": [[48.0, 64.0], [176.0, 192.0]]
  }
}
```

## Success Criteria

1. **Accuracy**: Spotify-style metrics correlate >0.8 with actual Spotify values on test dataset
2. **Performance**: Analyze a 5-minute track in <30 seconds on standard hardware
3. **Reliability**: Handle common audio formats (MP3, WAV, FLAC, M4A) without crashes
4. **Usability**: Single-command analysis with sensible defaults

## Non-Goals (v1.0)

- Real-time streaming analysis
- GUI application
- Cloud-based processing
- Recommendation engine
- Database/library management
- Direct DJ software integration

## Dependencies on External Research

- Krumhansl-Schmuckler key profiles for key detection
- Ellis (2007) beat tracking algorithm (implemented in librosa)
- ISMIR 2014 drop detection research for structure analysis

## Constraints

- Must work offline (no API dependencies for core features)
- Must be installable via pip
- Must run on macOS, Linux, and Windows
- Analysis should be deterministic (same input = same output)
