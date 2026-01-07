# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DJ-oriented audio analyzer using librosa to classify songs by audio features similar to Spotify's API (energy, acousticness, danceability, etc.). Designed to help DJs pick and mesh songs by providing practical mixing metrics beyond basic BPM and key.

**Primary Use Cases:**
- Track assessment for live mixing (tempo stability, mix-in/out friendliness)
- Set construction (drop detection, energy mapping, buildability)
- Harmonic mixing (key detection with Camelot wheel notation)
- EQ clash prevention (frequency weight profiling)

## Build & Development Commands

```bash
# Bootstrap environment (first time)
./init.sh

# Install dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/
pytest tests/test_feature.py::test_specific -v  # single test
pytest --cov=audio_analyzer tests/              # with coverage

# Run analysis
python -m audio_analyzer analyze path/to/track.mp3
python -m audio_analyzer batch path/to/folder/ --output results.json

# Lint and format
ruff check src/
ruff format src/
```

## Architecture

```
src/audio_analyzer/
├── core/
│   ├── loader.py          # load_audio(), segment_audio(), validate_audio()
│   └── cache.py           # Feature caching by file hash + params
├── features/              # Each module exposes extract_*(y, sr) -> dataclass
│   ├── spectral.py        # SpectralFeatures: centroid, bandwidth, rolloff, flatness, contrast
│   ├── rhythm.py          # RhythmFeatures: tempo, beats, stability, groove_type
│   ├── energy.py          # EnergyFeatures: rms_curve, dynamic_range, peak_to_avg
│   ├── harmonic.py        # HarmonicFeatures: key, mode, camelot, chroma
│   ├── structure.py       # StructureFeatures: drops, breakdowns, builds, intro/outro
│   └── vocal.py           # VocalFeatures: has_vocals, vocal_segments, vocal_ratio
├── classifiers/           # Combine low-level features into high-level metrics
│   ├── spotify_style.py   # compute_energy(), compute_danceability(), etc. (0.0-1.0)
│   └── dj_metrics.py      # compute_mix_in_score(), classify_frequency_weight(), etc.
├── analysis/
│   └── pipeline.py        # AudioAnalyzer class orchestrating full analysis
└── output/
    └── formatters.py      # to_json(), to_csv_row(), to_human_readable()
```

## Key Design Patterns

### Feature Extraction Contract
Each feature module follows this pattern:
```python
@dataclass
class FeatureResult:
    # typed fields

def extract_feature(y: np.ndarray, sr: int, **kwargs) -> FeatureResult:
    # Always takes audio signal (y) and sample rate (sr)
    # Returns typed dataclass, never raw dicts
```

### Harmonic-Percussive Separation
Use HPSS for cleaner results:
- Percussive signal for beat tracking: `librosa.beat.beat_track(y=y_perc, sr=sr)`
- Harmonic signal for key detection: `librosa.feature.chroma_cqt(y=y_harm, sr=sr)`

### Segment Analysis Helper
```python
from audio_analyzer.core.loader import segment_audio
intro = segment_audio(y, sr, 0, 30)      # First 30 seconds
outro = segment_audio(y, sr, -30, None)  # Last 30 seconds
```

### Normalization Strategy
- Spotify-style metrics: 0.0-1.0 range using percentile normalization
- DJ metrics: Domain-specific scales (BPM as float, Camelot as string)
- Never use per-track min-max; use reference dataset percentiles

## DJ Feature Implementation Notes

### Beat Grid Stability
```python
tempo_curve = librosa.feature.tempo(y=y, sr=sr, aggregate=None)
stability = 1.0 / (1.0 + np.std(tempo_curve) / np.mean(tempo_curve))
```
- `stable` (σ < 0.5 BPM): Electronic, quantized
- `slight_drift` (0.5-2 BPM): Live electronic
- `human_feel` (σ > 2 BPM): Live recording, needs manual sync

### Mix-In/Out Score Components
| Factor | Weight | Measurement |
|--------|--------|-------------|
| Low spectral complexity | 0.3 | 1 - spectral_flatness |
| Strong beats | 0.3 | onset_strength mean |
| No vocals | 0.2 | 1 - vocal_band_energy |
| Consistent energy | 0.2 | 1 / (1 + rms_std) |

### Drop Detection Algorithm
1. Compute RMS energy envelope with 1-second smoothing
2. Find segment boundaries via novelty function
3. Classify boundary as drop if:
   - Energy increases >50% across boundary
   - Sub-bass (20-100Hz) energy increases significantly
   - Preceded by 4+ bar build section

### Key Detection (Krumhansl-Schmuckler)
```python
chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
chroma_avg = np.mean(chroma, axis=1)
# Correlate with major/minor key profiles for all 12 roots
# Return highest correlation
```

### Camelot Wheel Mapping
```python
CAMELOT = {
    ('C', 'major'): '8B', ('A', 'minor'): '8A',
    ('G', 'major'): '9B', ('E', 'minor'): '9A',
    # ... full mapping in features/harmonic.py
}
# Compatible keys: same number OR adjacent numbers (8A ↔ 7A, 8A ↔ 9A, 8A ↔ 8B)
```

### Frequency Weight Classification
| Band | Range | Classification Threshold |
|------|-------|-------------------------|
| Sub-bass | 20-60 Hz | >0.4 energy = bass_heavy |
| High | 6000-20000 Hz | >0.3 energy = bright |
| Mid | 500-2000 Hz | >0.4 energy = mid_focused |

## Session Management

Following [Anthropic's long-running agent patterns](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents):

1. **Session startup**: Run `./init.sh`, read `claude-progress.txt`, run `pytest`
2. **Feature tracking**: Check `features.json` for next incomplete feature
3. **Incremental commits**: One feature per commit with descriptive message
4. **Session end**: Update `claude-progress.txt` and `features.json` before closing

## Reference Documentation

- `docs/PROJECT_OVERVIEW.md` - Vision, success criteria, output format spec
- `docs/RESEARCH.md` - MIR theory, Spotify feature analysis, algorithm references
- `docs/LIBROSA_GUIDE.md` - librosa API reference with code examples
- `docs/IMPLEMENTATION_PLAN.md` - Phased implementation with task checklists

## Algorithm References

- **Beat Tracking**: Ellis (2007) dynamic programming - `librosa.beat.beat_track`
- **Key Detection**: Krumhansl-Schmuckler (1990) key profiles
- **Drop Detection**: ISMIR 2014 "Detecting Drops in Electronic Dance Music"
- **HPSS**: Fitzgerald (2010) median filtering - `librosa.effects.hpss`
