# Audio Classification Research

## Table of Contents
1. [Music Information Retrieval (MIR) Fundamentals](#mir-fundamentals)
2. [Spotify Audio Features Analysis](#spotify-audio-features)
3. [Feature Extraction Techniques](#feature-extraction)
4. [DJ-Specific Classification Requirements](#dj-classification)
5. [Algorithm References](#algorithms)

---

## MIR Fundamentals

Music Information Retrieval (MIR) is an interdisciplinary field combining digital signal processing, machine learning, and musicology to extract meaningful information from audio.

### Feature Hierarchy

| Level | Features | Examples |
|-------|----------|----------|
| **Low-level** | Time/frequency domain | Zero-crossing rate, spectral centroid, RMS energy |
| **Mid-level** | Derived patterns | MFCCs, chroma features, onset strength |
| **High-level** | Semantic concepts | Genre, mood, key, structure |

### Core Signal Processing Concepts

**Time Domain Analysis**
- Waveform amplitude over time
- Zero-crossing rate: frequency of sign changes (correlates with noisiness)
- RMS energy: overall signal power per frame

**Frequency Domain Analysis**
- Fourier Transform converts time signal to frequency spectrum
- Short-Time Fourier Transform (STFT): windowed FFT for time-frequency analysis
- Mel scale: perceptually-motivated frequency scaling

**Spectrogram Representations**
```
Linear Spectrogram → frequency resolution prioritized
Mel Spectrogram → perceptual frequency scaling
Constant-Q Transform → logarithmic frequency resolution (better for music)
Chromagram → pitch class energy (12 bins per octave)
```

---

## Spotify Audio Features

Spotify's API provides these audio features, which we aim to replicate:

### Energy (0.0 - 1.0)
*"Perceptual measure of intensity and activity"*

**Contributing Factors:**
- Dynamic range compression
- Perceived loudness (LUFS)
- Timbre brightness
- Onset rate (attack density)
- General spectral entropy

**Implementation Approach:**
1. Compute RMS energy envelope
2. Calculate spectral centroid (brightness)
3. Measure onset strength variance
4. Compute dynamic range (peak-to-average ratio)
5. Train regression model on Spotify-labeled dataset

### Danceability (0.0 - 1.0)
*"How suitable a track is for dancing"*

**Contributing Factors:**
- Tempo (optimal range: 100-130 BPM)
- Rhythm stability
- Beat strength
- Overall regularity

**Implementation Approach:**
1. Extract beat positions via beat tracking
2. Compute tempo stability (BPM variance)
3. Measure beat strength from onset envelope
4. Calculate rhythmic regularity via autocorrelation
5. Combine into weighted score

### Acousticness (0.0 - 1.0)
*"Confidence the track is acoustic"*

**Contributing Factors:**
- Spectral flatness (electronic sounds are often more "flat")
- Harmonic-to-noise ratio
- Absence of synthesizer signatures
- Natural instrument timbre characteristics

**Implementation Approach:**
1. Compute spectral flatness per frame
2. Harmonic-percussive separation ratio
3. Analyze attack/decay profiles (natural vs synthetic)
4. MFCCs trained on acoustic vs electronic dataset

### Instrumentalness (0.0 - 1.0)
*"Predicts whether a track contains no vocals"*

**Contributing Factors:**
- Energy in vocal frequency range (300Hz - 3400Hz)
- Formant presence detection
- Spectral variance in speech band

**Implementation Approach:**
1. Band-pass filter for vocal range
2. Compute formant-like spectral peaks
3. Measure spectral flux in vocal band
4. Optional: Use Spleeter for vocal separation, measure separated vocal energy

### Valence (0.0 - 1.0)
*"Musical positiveness conveyed"*

**Contributing Factors:**
- Major vs minor mode
- Tempo (faster = more positive)
- Harmonic brightness
- Rhythmic energy

**Implementation Approach:**
1. Detect key (major adds positivity)
2. Factor tempo into score
3. Compute spectral centroid average
4. Correlate with danceability

### Liveness (0.0 - 1.0)
*"Presence of an audience in the recording"*

**Contributing Factors:**
- Crowd noise signatures
- Room reverb characteristics
- Applause detection
- Natural acoustic environment cues

**Implementation Approach:**
1. Detect broadband noise patterns (crowd)
2. Analyze reverb tail characteristics
3. Impulse response estimation
4. Train classifier on live vs studio recordings

---

## Feature Extraction Techniques

### Spectral Features

| Feature | Formula/Description | Musical Meaning |
|---------|---------------------|-----------------|
| **Spectral Centroid** | Weighted mean of frequencies | Brightness/brilliance |
| **Spectral Bandwidth** | Weighted std dev of frequencies | Tonal width |
| **Spectral Rolloff** | Frequency below which X% energy lies | High-frequency content |
| **Spectral Contrast** | Peak-valley difference per band | Harmonic structure |
| **Spectral Flatness** | Geometric/arithmetic mean ratio | Noise vs tone |
| **Spectral Flux** | Frame-to-frame spectral change | Onset/attack detection |

### Rhythm Features

| Feature | Description | DJ Relevance |
|---------|-------------|--------------|
| **Tempo (BPM)** | Beats per minute | Core mixing parameter |
| **Beat Positions** | Frame indices of beats | Sync points |
| **Onset Strength** | Attack envelope | Drop/hit detection |
| **Tempogram** | Local tempo variation | Tempo stability |
| **Pulse Clarity** | Rhythmic regularity | Mix predictability |

### Tonal Features

| Feature | Description | DJ Relevance |
|---------|-------------|--------------|
| **Chroma (12-bin)** | Pitch class energy distribution | Key detection |
| **Tonnetz** | Tonal centroid features | Harmonic relationships |
| **Key Estimate** | Detected musical key | Harmonic mixing |
| **Mode** | Major/minor classification | Energy/mood |

### Temporal Features

| Feature | Description | DJ Relevance |
|---------|-------------|--------------|
| **RMS Energy Curve** | Loudness over time | Energy mapping |
| **Zero-Crossing Rate** | Signal noisiness | Texture classification |
| **MFCC** | Timbral fingerprint | Sound similarity |

---

## DJ-Specific Classification

### Beat Grid Stability

**Problem**: Live recordings and older tracks have tempo drift that causes sync issues.

**Algorithm**:
```python
# Compute local tempo estimates
tempo_curve = librosa.feature.tempo(y=y, sr=sr, aggregate=None)
# Calculate stability as inverse of variance
stability = 1.0 / (1.0 + np.std(tempo_curve) / np.mean(tempo_curve))
```

**Classification**:
- `stable` (σ < 0.5 BPM): Electronic, quantized
- `slight_drift` (0.5 < σ < 2 BPM): Live electronic, tight band
- `human_feel` (σ > 2 BPM): Live recording, needs manual sync

### Mix-In/Mix-Out Friendliness

**Problem**: Need to identify clean intro/outro sections for mixing.

**Analysis Segments**:
- Intro: First 30 seconds
- Outro: Last 30 seconds

**Scoring Criteria**:
| Factor | Weight | Measurement |
|--------|--------|-------------|
| Low spectral complexity | 0.3 | Spectral flatness |
| Strong beat presence | 0.3 | Onset strength |
| Absence of vocals | 0.2 | Vocal band energy |
| Consistent energy | 0.2 | RMS variance |

**Score Calculation**:
```python
def mix_score(segment):
    complexity = 1 - np.mean(spectral_flatness(segment))
    beat_strength = np.mean(onset_strength(segment))
    vocal_absence = 1 - vocal_energy(segment)
    consistency = 1 / (1 + np.std(rms(segment)))

    return 0.3*complexity + 0.3*beat_strength + 0.2*vocal_absence + 0.2*consistency
```

### Drop Detection

**Problem**: Identify the high-energy "drop" moments in electronic music.

**Characteristics of Drops**:
1. Preceded by energy build-up
2. Sharp increase in RMS energy
3. Introduction of bass/kick
4. High onset density

**Algorithm** (based on ISMIR 2014 research):
1. Segment track using novelty function
2. Compute energy delta at segment boundaries
3. Analyze sub-bass content introduction
4. Classify boundary as drop if:
   - Energy increases >50%
   - Sub-bass (20-100Hz) increases significantly
   - Preceded by 4+ bar build section

### Frequency Balance Classification

**Problem**: Tracks with conflicting frequency profiles clash when mixed.

**Frequency Bands**:
| Band | Range | Character |
|------|-------|-----------|
| Sub-bass | 20-60 Hz | Rumble, kick weight |
| Bass | 60-250 Hz | Bass guitar, kick body |
| Low-mid | 250-500 Hz | Warmth |
| Mid | 500-2000 Hz | Presence |
| High-mid | 2000-6000 Hz | Clarity, vocals |
| High | 6000-20000 Hz | Air, cymbals |

**Classification**:
```python
def frequency_weight(y, sr):
    # Compute energy per band
    bands = compute_band_energies(y, sr)

    if bands['sub_bass'] > 0.4:
        return 'bass_heavy'
    elif bands['high'] > 0.3:
        return 'bright'
    elif bands['mid'] > 0.4:
        return 'mid_focused'
    else:
        return 'balanced'
```

### Key Detection (Camelot)

**Algorithm**: Krumhansl-Schmuckler key-finding

1. Compute chromagram (12-bin pitch class energy)
2. Average across all frames
3. Correlate with major/minor key profiles
4. Return highest correlation key

**Camelot Wheel Mapping**:
```python
CAMELOT_MAP = {
    'C major': '8B', 'A minor': '8A',
    'G major': '9B', 'E minor': '9A',
    'D major': '10B', 'B minor': '10A',
    'A major': '11B', 'F# minor': '11A',
    'E major': '12B', 'C# minor': '12A',
    'B major': '1B', 'G# minor': '1A',
    'F# major': '2B', 'D# minor': '2A',
    'Db major': '3B', 'Bb minor': '3A',
    'Ab major': '4B', 'F minor': '4A',
    'Eb major': '5B', 'C minor': '5A',
    'Bb major': '6B', 'G minor': '6A',
    'F major': '7B', 'D minor': '7A',
}
```

**Compatible Keys** (for harmonic mixing):
- Same number (e.g., 8A ↔ 8B)
- Adjacent numbers (e.g., 8A ↔ 7A, 9A)

### Groove Type Classification

**Problem**: Match rhythmic patterns for smoother transitions.

**Categories**:
| Type | Description | Detection |
|------|-------------|-----------|
| `four_on_floor` | Steady kick every beat | Kick on beats 1,2,3,4 |
| `breakbeat` | Syncopated, broken rhythm | Irregular onset pattern |
| `half_time` | Snare on 3 only | Sparse high-frequency onsets |
| `shuffle` | Swung timing | Offset from grid positions |
| `polyrhythmic` | Multiple rhythm layers | Complex autocorrelation |

---

## Algorithms

### Beat Tracking
**Ellis (2007) Dynamic Programming**
- Onset strength envelope computation
- Tempo estimation via autocorrelation
- Beat sequence optimization via dynamic programming
- Reference: *"Beat tracking by dynamic programming"*, Journal of New Music Research

### Key Detection
**Krumhansl-Schmuckler (1990)**
- Based on probe-tone experiments
- Major profile: emphasizes tonic, dominant, mediant
- Minor profile: adjusted for minor mode tendencies
- Reference: *"Cognitive Foundations of Musical Pitch"*

### Drop Detection
**ISMIR 2014**
- Segment boundary detection
- SVM classification on energy features
- Temporal structure modeling
- Reference: *"Detecting Drops in Electronic Dance Music"*

### Harmonic-Percussive Separation
**Fitzgerald (2010)**
- Median filtering on spectrogram
- Horizontal median → harmonic
- Vertical median → percussive
- Implemented in librosa as `hpss()`

---

## References

### Academic Papers
1. Ellis, D.P.W. (2007). "Beat tracking by dynamic programming." *Journal of New Music Research*, 36(1), 51-60.
2. Krumhansl, C.L. (1990). *Cognitive Foundations of Musical Pitch*. Oxford University Press.
3. Yadati, K. et al. (2014). "Detecting Drops in Electronic Dance Music." *ISMIR 2014*.
4. Fitzgerald, D. (2010). "Harmonic/percussive separation using median filtering." *DAFx*.

### Online Resources
- [librosa documentation](https://librosa.org/doc/latest/)
- [Spotify Audio Features API](https://developer.spotify.com/documentation/web-api/reference/get-audio-features)
- [Music Information Retrieval](https://musicinformationretrieval.com/)
- [ISMIR Resources](https://ismir.net/resources/software-tools/)
