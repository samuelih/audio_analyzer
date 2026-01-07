# Implementation Plan

Based on best practices from [Anthropic's guide on effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents).

---

## Architecture Principles

### Incremental Development
- Each phase produces working, testable code
- Features are implemented one at a time with verification
- Git commits mark progress points for potential rollback

### State Management
- `claude-progress.txt` tracks implementation status
- Feature checklist in JSON format prevents premature completion marking
- Each session begins by reading progress and running verification

### Testing Strategy
- Unit tests for each feature extractor
- Integration tests for the full pipeline
- Reference dataset for regression testing

---

## Project Structure

```
audio_analyzer/
├── CLAUDE.md                    # Agent context
├── claude-progress.txt          # Session state tracking
├── init.sh                      # Environment setup script
├── pyproject.toml               # Package configuration
├── src/
│   └── audio_analyzer/
│       ├── __init__.py
│       ├── __main__.py          # CLI entry point
│       ├── core/
│       │   ├── __init__.py
│       │   ├── loader.py        # Audio loading & normalization
│       │   └── cache.py         # Feature caching
│       ├── features/
│       │   ├── __init__.py
│       │   ├── spectral.py      # Spectral feature extractors
│       │   ├── rhythm.py        # Tempo, beats, onset
│       │   ├── energy.py        # RMS, dynamics
│       │   ├── harmonic.py      # Key, chroma, mode
│       │   ├── structure.py     # Drops, breakdowns, builds
│       │   └── vocal.py         # Vocal detection
│       ├── classifiers/
│       │   ├── __init__.py
│       │   ├── spotify_style.py # Energy, danceability, etc.
│       │   └── dj_metrics.py    # Mix scores, groove type
│       ├── analysis/
│       │   ├── __init__.py
│       │   └── pipeline.py      # Full track analysis orchestration
│       └── output/
│           ├── __init__.py
│           └── formatters.py    # JSON, CSV, text output
├── tests/
│   ├── conftest.py              # Fixtures (test audio files)
│   ├── test_loader.py
│   ├── test_spectral.py
│   ├── test_rhythm.py
│   ├── test_energy.py
│   ├── test_harmonic.py
│   ├── test_structure.py
│   ├── test_vocal.py
│   ├── test_classifiers.py
│   └── test_pipeline.py
├── data/
│   ├── test_audio/              # Small test clips
│   └── reference/               # Ground truth for validation
└── docs/
    ├── PROJECT_OVERVIEW.md
    ├── RESEARCH.md
    ├── LIBROSA_GUIDE.md
    └── IMPLEMENTATION_PLAN.md
```

---

## Phase 0: Project Bootstrap

### Objective
Set up development environment and project skeleton.

### Tasks

- [ ] **0.1** Create `pyproject.toml` with dependencies
  ```toml
  [project]
  name = "audio-analyzer"
  version = "0.1.0"
  requires-python = ">=3.10"
  dependencies = [
      "librosa>=0.10.0",
      "numpy>=1.24.0",
      "scipy>=1.10.0",
      "scikit-learn>=1.3.0",
      "click>=8.0.0",
      "pydantic>=2.0.0",
  ]

  [project.optional-dependencies]
  dev = [
      "pytest>=7.0.0",
      "pytest-cov>=4.0.0",
      "ruff>=0.1.0",
  ]
  vocal = [
      "spleeter>=2.3.0",
  ]

  [project.scripts]
  audio-analyzer = "audio_analyzer.__main__:cli"
  ```

- [ ] **0.2** Create `init.sh` bootstrap script
  ```bash
  #!/bin/bash
  set -e

  # Create virtual environment if not exists
  if [ ! -d ".venv" ]; then
      python3 -m venv .venv
  fi

  source .venv/bin/activate
  pip install -e ".[dev]"

  # Verify installation
  python -c "import librosa; print(f'librosa {librosa.__version__} installed')"
  python -c "import audio_analyzer; print('Package installed successfully')"

  echo "Environment ready. Run 'source .venv/bin/activate' to activate."
  ```

- [ ] **0.3** Create package structure with `__init__.py` files

- [ ] **0.4** Create basic CLI skeleton in `__main__.py`

- [ ] **0.5** Create `claude-progress.txt` with feature checklist

- [ ] **0.6** Verify: `pip install -e ".[dev]"` succeeds, `audio-analyzer --help` works

### Exit Criteria
- Package installs without errors
- CLI shows help message
- All directories exist with proper `__init__.py`

---

## Phase 1: Core Infrastructure

### Objective
Build audio loading, caching, and output formatting.

### Tasks

- [ ] **1.1** Implement `core/loader.py`
  ```python
  # Functions needed:
  # - load_audio(path, sr=22050, mono=True) -> (y, sr)
  # - get_duration(path) -> float
  # - validate_audio(path) -> bool
  # - segment_audio(y, sr, start_sec, end_sec) -> y_segment
  ```

- [ ] **1.2** Implement `core/cache.py`
  ```python
  # Functions needed:
  # - get_cache_key(filepath, feature_name, params) -> str
  # - load_cached(cache_key) -> Optional[np.ndarray]
  # - save_cached(cache_key, data) -> None
  # - clear_cache(filepath=None) -> None
  ```

- [ ] **1.3** Define data models in `__init__.py` or `models.py`
  ```python
  from pydantic import BaseModel

  class SpotifyStyleFeatures(BaseModel):
      energy: float
      danceability: float
      acousticness: float
      instrumentalness: float
      valence: float
      liveness: float

  class DJMetrics(BaseModel):
      bpm: float
      bpm_stability: float
      key: str
      key_confidence: float
      mix_in_score: float
      mix_out_score: float
      frequency_weight: str
      groove_type: str

  class TrackStructure(BaseModel):
      drops: list[float]
      breakdowns: list[tuple[float, float]]
      vocal_segments: list[tuple[float, float]]
      build_sections: list[tuple[float, float]]

  class AnalysisResult(BaseModel):
      filename: str
      duration_seconds: float
      spotify_style: SpotifyStyleFeatures
      dj_metrics: DJMetrics
      structure: TrackStructure
  ```

- [ ] **1.4** Implement `output/formatters.py`
  ```python
  # Functions needed:
  # - to_json(result: AnalysisResult, indent=2) -> str
  # - to_csv_row(result: AnalysisResult) -> dict
  # - to_human_readable(result: AnalysisResult) -> str
  ```

- [ ] **1.5** Write tests for loader and formatters

- [ ] **1.6** Verify: Load test MP3, format output, run tests pass

### Exit Criteria
- `load_audio()` handles MP3, WAV, FLAC
- Output formatters produce valid JSON
- All tests pass

---

## Phase 2: Spectral Features

### Objective
Implement low-level spectral feature extraction.

### Tasks

- [ ] **2.1** Implement `features/spectral.py`
  ```python
  @dataclass
  class SpectralFeatures:
      centroid_mean: float
      centroid_std: float
      bandwidth_mean: float
      rolloff_mean: float
      flatness_mean: float
      contrast: np.ndarray  # per-band
      zcr_mean: float

  def extract_spectral(y: np.ndarray, sr: int) -> SpectralFeatures:
      ...
  ```

- [ ] **2.2** Implement frequency band energy analysis
  ```python
  def compute_band_energies(y, sr) -> dict[str, float]:
      """Returns energy in sub_bass, bass, low_mid, mid, high_mid, high bands."""
      ...
  ```

- [ ] **2.3** Write unit tests with known audio samples

- [ ] **2.4** Verify: Features match expected ranges for test clips

### Exit Criteria
- All spectral features compute without errors
- Values are in expected ranges
- Tests pass with synthetic and real audio

---

## Phase 3: Rhythm Features

### Objective
Implement tempo, beat tracking, and rhythm analysis.

### Tasks

- [ ] **3.1** Implement `features/rhythm.py`
  ```python
  @dataclass
  class RhythmFeatures:
      tempo: float
      tempo_confidence: float
      beat_frames: np.ndarray
      beat_times: np.ndarray
      tempo_stability: float
      onset_strength_mean: float

  def extract_rhythm(y: np.ndarray, sr: int) -> RhythmFeatures:
      ...
  ```

- [ ] **3.2** Implement tempo stability analysis
  ```python
  def analyze_tempo_stability(y, sr) -> tuple[float, float]:
      """Returns (stability_score, tempo_std)."""
      ...
  ```

- [ ] **3.3** Implement groove type classification
  ```python
  def classify_groove(y, sr, beat_frames) -> str:
      """Returns: four_on_floor, breakbeat, half_time, shuffle, polyrhythmic."""
      ...
  ```

- [ ] **3.4** Write tests comparing against known BPM tracks

- [ ] **3.5** Verify: Tempo within ±2 BPM of ground truth

### Exit Criteria
- Tempo detection accurate within ±2 BPM
- Beat positions align with audible beats
- Groove classification works for clear examples

---

## Phase 4: Energy Features

### Objective
Implement energy envelope and dynamic range analysis.

### Tasks

- [ ] **4.1** Implement `features/energy.py`
  ```python
  @dataclass
  class EnergyFeatures:
      rms_mean: float
      rms_std: float
      rms_curve: np.ndarray
      dynamic_range: float
      peak_to_average: float
      loudness_lufs: float  # Optional, requires pyloudnorm

  def extract_energy(y: np.ndarray, sr: int) -> EnergyFeatures:
      ...
  ```

- [ ] **4.2** Implement energy curve smoothing and normalization
  ```python
  def get_energy_envelope(y, sr, smooth_seconds=1.0) -> tuple[np.ndarray, np.ndarray]:
      """Returns (times, smoothed_rms)."""
      ...
  ```

- [ ] **4.3** Write tests for energy calculations

- [ ] **4.4** Verify: Energy curve reflects audible dynamics

### Exit Criteria
- RMS values normalized 0-1
- Dynamic range calculated correctly
- Energy curve captures loud/quiet sections

---

## Phase 5: Harmonic Features

### Objective
Implement key detection and harmonic analysis.

### Tasks

- [ ] **5.1** Implement `features/harmonic.py`
  ```python
  @dataclass
  class HarmonicFeatures:
      key: str  # e.g., "C major"
      key_camelot: str  # e.g., "8B"
      key_confidence: float
      mode: str  # "major" or "minor"
      chroma_mean: np.ndarray  # 12-element

  def extract_harmonic(y: np.ndarray, sr: int) -> HarmonicFeatures:
      ...
  ```

- [ ] **5.2** Implement Krumhansl-Schmuckler key detection
  ```python
  def detect_key(chroma: np.ndarray) -> tuple[str, str, float]:
      """Returns (key_name, mode, confidence)."""
      ...
  ```

- [ ] **5.3** Implement Camelot wheel mapping
  ```python
  def to_camelot(key: str, mode: str) -> str:
      """Convert key to Camelot notation."""
      ...

  def camelot_compatible(key1: str, key2: str) -> bool:
      """Check if two Camelot keys are mix-compatible."""
      ...
  ```

- [ ] **5.4** Write tests with tracks of known key

- [ ] **5.5** Verify: Key detection accuracy >70% on test set

### Exit Criteria
- Key detection matches known keys
- Camelot mapping is correct
- Confidence reflects detection quality

---

## Phase 6: Structure Detection

### Objective
Implement drop detection, breakdown mapping, and build analysis.

### Tasks

- [ ] **6.1** Implement `features/structure.py`
  ```python
  @dataclass
  class StructureFeatures:
      drops: list[float]  # timestamps
      breakdowns: list[tuple[float, float]]  # (start, end)
      builds: list[tuple[float, float]]
      intro_end: float
      outro_start: float

  def extract_structure(y: np.ndarray, sr: int, energy_curve: np.ndarray) -> StructureFeatures:
      ...
  ```

- [ ] **6.2** Implement drop detection
  ```python
  def detect_drops(y, sr, energy_curve) -> list[float]:
      """Find timestamps where energy increases sharply after build."""
      ...
  ```

- [ ] **6.3** Implement breakdown detection
  ```python
  def detect_breakdowns(energy_curve, times, threshold=0.3) -> list[tuple[float, float]]:
      """Find low-energy sections."""
      ...
  ```

- [ ] **6.4** Implement build section detection
  ```python
  def detect_builds(energy_curve, times, drop_times) -> list[tuple[float, float]]:
      """Find energy ramp-ups preceding drops."""
      ...
  ```

- [ ] **6.5** Write tests with EDM tracks of known structure

- [ ] **6.6** Verify: Drops detected within ±2 seconds of manual labels

### Exit Criteria
- Drop detection finds main drops in EDM tracks
- Breakdown/build detection is reasonable
- No false positives in non-EDM genres

---

## Phase 7: Vocal Detection

### Objective
Implement vocal presence detection and segment identification.

### Tasks

- [ ] **7.1** Implement `features/vocal.py` (basic approach)
  ```python
  @dataclass
  class VocalFeatures:
      has_vocals: bool
      vocal_ratio: float  # 0-1, portion of track with vocals
      vocal_segments: list[tuple[float, float]]

  def extract_vocal_features(y: np.ndarray, sr: int) -> VocalFeatures:
      ...
  ```

- [ ] **7.2** Implement spectral-based vocal detection
  ```python
  def detect_vocals_spectral(y, sr) -> np.ndarray:
      """Returns per-frame vocal probability based on spectral features."""
      # Focus on 300-3400 Hz range
      # Look for formant-like patterns
      ...
  ```

- [ ] **7.3** (Optional) Implement Spleeter-based detection
  ```python
  def detect_vocals_spleeter(filepath: str) -> np.ndarray:
      """Use Spleeter to separate and measure vocal energy."""
      ...
  ```

- [ ] **7.4** Write tests with vocal and instrumental tracks

- [ ] **7.5** Verify: Correctly identifies vocal vs instrumental

### Exit Criteria
- Binary vocal classification >85% accurate
- Vocal segments roughly align with actual vocals
- Works without Spleeter (optional enhancement)

---

## Phase 8: Spotify-Style Classifiers

### Objective
Combine low-level features into Spotify-compatible metrics.

### Tasks

- [ ] **8.1** Implement `classifiers/spotify_style.py`
  ```python
  def compute_energy(spectral: SpectralFeatures, energy: EnergyFeatures, rhythm: RhythmFeatures) -> float:
      """Compute 0-1 energy score."""
      ...

  def compute_danceability(rhythm: RhythmFeatures, energy: EnergyFeatures) -> float:
      """Compute 0-1 danceability score."""
      ...

  def compute_acousticness(spectral: SpectralFeatures) -> float:
      """Compute 0-1 acousticness score."""
      ...

  def compute_instrumentalness(vocal: VocalFeatures) -> float:
      """Compute 0-1 instrumentalness score."""
      ...

  def compute_valence(harmonic: HarmonicFeatures, rhythm: RhythmFeatures, spectral: SpectralFeatures) -> float:
      """Compute 0-1 valence (positiveness) score."""
      ...

  def compute_liveness(spectral: SpectralFeatures, energy: EnergyFeatures) -> float:
      """Compute 0-1 liveness score."""
      ...
  ```

- [ ] **8.2** Calibrate against Spotify API values
  - Collect tracks with known Spotify features
  - Adjust weights to maximize correlation

- [ ] **8.3** Write tests comparing to Spotify ground truth

- [ ] **8.4** Verify: Correlation >0.7 with Spotify values

### Exit Criteria
- All 6 Spotify-style metrics implemented
- Values in 0-1 range
- Reasonable correlation with Spotify API

---

## Phase 9: DJ Metrics Classifiers

### Objective
Implement DJ-specific metrics from low-level features.

### Tasks

- [ ] **9.1** Implement `classifiers/dj_metrics.py`
  ```python
  def compute_mix_in_score(y, sr) -> float:
      """Analyze first 30 seconds for mix-friendliness."""
      ...

  def compute_mix_out_score(y, sr) -> float:
      """Analyze last 30 seconds for mix-friendliness."""
      ...

  def classify_frequency_weight(spectral: SpectralFeatures) -> str:
      """Returns: bass_heavy, bright, mid_focused, balanced."""
      ...

  def compute_buildability(energy: EnergyFeatures, structure: StructureFeatures) -> float:
      """How well does energy ramp? 0-1 score."""
      ...
  ```

- [ ] **9.2** Combine all metrics into `DJMetrics` model

- [ ] **9.3** Write tests with tracks of known characteristics

- [ ] **9.4** Verify: Metrics match DJ intuition on test set

### Exit Criteria
- All DJ metrics implemented
- Mix scores reflect intro/outro quality
- Frequency weight matches audible character

---

## Phase 10: Analysis Pipeline

### Objective
Orchestrate full track analysis with clean API.

### Tasks

- [ ] **10.1** Implement `analysis/pipeline.py`
  ```python
  class AudioAnalyzer:
      def __init__(self, use_cache=True, use_spleeter=False):
          ...

      def analyze(self, filepath: str) -> AnalysisResult:
          """Run full analysis on a single track."""
          ...

      def analyze_batch(self, filepaths: list[str]) -> list[AnalysisResult]:
          """Analyze multiple tracks."""
          ...
  ```

- [ ] **10.2** Implement progress callbacks for batch processing

- [ ] **10.3** Write integration tests

- [ ] **10.4** Verify: Full pipeline produces valid output

### Exit Criteria
- Single track analysis completes in <30 seconds
- Batch processing works with progress updates
- Output validates against Pydantic models

---

## Phase 11: CLI Interface

### Objective
Complete command-line interface for end users.

### Tasks

- [ ] **11.1** Implement CLI commands in `__main__.py`
  ```python
  @click.group()
  def cli():
      pass

  @cli.command()
  @click.argument('filepath')
  @click.option('--output', '-o', type=click.Choice(['json', 'text', 'csv']))
  @click.option('--no-cache', is_flag=True)
  def analyze(filepath, output, no_cache):
      """Analyze a single audio file."""
      ...

  @cli.command()
  @click.argument('directory')
  @click.option('--output', '-o', type=click.Path())
  @click.option('--format', type=click.Choice(['json', 'csv']))
  def batch(directory, output, format):
      """Analyze all audio files in a directory."""
      ...

  @cli.command()
  def clear_cache():
      """Clear the feature cache."""
      ...
  ```

- [ ] **11.2** Add progress bars for batch processing

- [ ] **11.3** Write CLI tests

- [ ] **11.4** Verify: All commands work as expected

### Exit Criteria
- `audio-analyzer analyze track.mp3` produces output
- `audio-analyzer batch folder/` processes all files
- Error messages are helpful

---

## Phase 12: Documentation & Polish

### Objective
Finalize documentation and prepare for release.

### Tasks

- [ ] **12.1** Write README.md with installation and usage

- [ ] **12.2** Add docstrings to all public functions

- [ ] **12.3** Create example scripts

- [ ] **12.4** Run full test suite, fix any failures

- [ ] **12.5** Performance optimization pass

- [ ] **12.6** Verify: README instructions work from scratch

### Exit Criteria
- Fresh install following README succeeds
- All tests pass
- Performance meets targets (<30s per track)

---

## Feature Checklist (JSON)

Save this to `features.json` for tracking:

```json
{
  "features": [
    {"id": "0.1", "category": "bootstrap", "description": "Create pyproject.toml", "passes": false},
    {"id": "0.2", "category": "bootstrap", "description": "Create init.sh", "passes": false},
    {"id": "0.3", "category": "bootstrap", "description": "Create package structure", "passes": false},
    {"id": "0.4", "category": "bootstrap", "description": "Create CLI skeleton", "passes": false},
    {"id": "0.5", "category": "bootstrap", "description": "Create progress tracking", "passes": false},
    {"id": "1.1", "category": "core", "description": "Implement loader.py", "passes": false},
    {"id": "1.2", "category": "core", "description": "Implement cache.py", "passes": false},
    {"id": "1.3", "category": "core", "description": "Define data models", "passes": false},
    {"id": "1.4", "category": "core", "description": "Implement formatters", "passes": false},
    {"id": "2.1", "category": "features", "description": "Spectral features", "passes": false},
    {"id": "2.2", "category": "features", "description": "Band energy analysis", "passes": false},
    {"id": "3.1", "category": "features", "description": "Rhythm features", "passes": false},
    {"id": "3.2", "category": "features", "description": "Tempo stability", "passes": false},
    {"id": "3.3", "category": "features", "description": "Groove classification", "passes": false},
    {"id": "4.1", "category": "features", "description": "Energy features", "passes": false},
    {"id": "4.2", "category": "features", "description": "Energy envelope", "passes": false},
    {"id": "5.1", "category": "features", "description": "Harmonic features", "passes": false},
    {"id": "5.2", "category": "features", "description": "Key detection", "passes": false},
    {"id": "5.3", "category": "features", "description": "Camelot mapping", "passes": false},
    {"id": "6.1", "category": "features", "description": "Structure detection", "passes": false},
    {"id": "6.2", "category": "features", "description": "Drop detection", "passes": false},
    {"id": "6.3", "category": "features", "description": "Breakdown detection", "passes": false},
    {"id": "6.4", "category": "features", "description": "Build detection", "passes": false},
    {"id": "7.1", "category": "features", "description": "Vocal detection", "passes": false},
    {"id": "8.1", "category": "classifiers", "description": "Spotify-style metrics", "passes": false},
    {"id": "8.2", "category": "classifiers", "description": "Calibration", "passes": false},
    {"id": "9.1", "category": "classifiers", "description": "DJ metrics", "passes": false},
    {"id": "10.1", "category": "pipeline", "description": "Analysis pipeline", "passes": false},
    {"id": "11.1", "category": "cli", "description": "CLI commands", "passes": false},
    {"id": "12.1", "category": "docs", "description": "README", "passes": false}
  ]
}
```

---

## Session Startup Protocol

Each development session should begin with:

1. Run `source .venv/bin/activate`
2. Run `./init.sh` to verify environment
3. Read `claude-progress.txt` for last session context
4. Read `features.json` for incomplete features
5. Run `pytest` to verify current state
6. Select next incomplete feature
7. Implement and test
8. Update `features.json` and `claude-progress.txt`
9. Commit with descriptive message

---

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| Tempo detection fails on complex rhythms | Fall back to user-provided BPM; flag low confidence |
| Key detection inaccurate | Provide confidence score; support manual override |
| Spotify metric calibration difficult | Start with heuristic approach; refine with data |
| Vocal detection false positives | Conservative thresholds; optional Spleeter for accuracy |
| Long analysis times | Implement caching; optimize hot paths; parallel processing |
