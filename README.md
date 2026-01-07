# Audio Analyzer

DJ-oriented audio analyzer using librosa to classify songs by audio features similar to Spotify's API.

## Features

### Spotify-Style Metrics (0.0-1.0)
- **Energy** - Perceived intensity and activity
- **Danceability** - Suitability for dancing
- **Acousticness** - Confidence the track is acoustic
- **Instrumentalness** - Confidence no vocals present
- **Valence** - Musical positiveness
- **Liveness** - Presence of audience

### DJ-Specific Metrics
- **BPM & Stability** - Tempo with variance analysis
- **Key (Camelot)** - Musical key in DJ notation
- **Mix-In/Out Score** - Intro/outro mix-friendliness
- **Frequency Weight** - Bass-heavy, bright, mid-focused, or balanced
- **Groove Type** - Four-on-floor, breakbeat, half-time, etc.

### Track Structure
- Drop detection with timestamps
- Breakdown and build section mapping
- Vocal segment detection
- Intro/outro boundaries

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd audio_analyzer

# Install in development mode
pip install -e ".[dev]"
```

## Usage

### Command Line

```bash
# Analyze a single track
audio-analyzer analyze track.mp3

# Output as JSON
audio-analyzer analyze track.mp3 --output json

# Save results to file
audio-analyzer analyze track.mp3 --save results.json

# Batch analyze a directory
audio-analyzer batch ./music/ --output results.json

# Check key compatibility
audio-analyzer compatible 8A 9A
```

### Python API

```python
from audio_analyzer import AudioAnalyzer

# Create analyzer
analyzer = AudioAnalyzer()

# Analyze a track
result = analyzer.analyze("track.mp3")

# Access results
print(f"BPM: {result.dj_metrics.bpm}")
print(f"Key: {result.dj_metrics.key}")
print(f"Energy: {result.spotify_style.energy}")
print(f"Drops at: {result.structure.drops}")

# Batch analysis
results = analyzer.analyze_batch(["track1.mp3", "track2.mp3"])
```

## Output Example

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
    "vocal_segments": [[32.0, 64.0], [160.0, 192.0]]
  }
}
```

## Development

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=audio_analyzer tests/

# Lint
ruff check src/

# Format
ruff format src/
```

## Supported Formats

- MP3, WAV, FLAC, OGG, M4A, AAC

## Requirements

- Python 3.10+
- librosa
- numpy, scipy, scikit-learn
- click (CLI)
- pydantic (data validation)

## License

MIT
