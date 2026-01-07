"""Output formatting for analysis results."""

import csv
import json
from pathlib import Path
from typing import Any

from audio_analyzer.models import AnalysisResult


def to_json(result: AnalysisResult, indent: int = 2) -> str:
    """
    Convert analysis result to JSON string.

    Args:
        result: Analysis result
        indent: JSON indentation level

    Returns:
        JSON string
    """
    return result.model_dump_json(indent=indent)


def to_dict(result: AnalysisResult) -> dict[str, Any]:
    """
    Convert analysis result to dictionary.

    Args:
        result: Analysis result

    Returns:
        Dictionary representation
    """
    return result.model_dump()


def to_csv_row(result: AnalysisResult) -> dict[str, Any]:
    """
    Flatten analysis result for CSV output.

    Args:
        result: Analysis result

    Returns:
        Flat dictionary suitable for CSV DictWriter
    """
    data = result.model_dump()

    flat = {
        "filename": data["filename"],
        "duration_seconds": data["duration_seconds"],
        "sample_rate": data["sample_rate"],
    }

    # Flatten spotify_style
    for key, val in data["spotify_style"].items():
        flat[f"spotify_{key}"] = val

    # Flatten dj_metrics
    for key, val in data["dj_metrics"].items():
        flat[f"dj_{key}"] = val

    # Flatten structure (convert lists to counts/strings)
    struct = data["structure"]
    flat["drop_count"] = len(struct["drops"])
    flat["drops"] = ";".join(f"{t:.1f}" for t in struct["drops"])
    flat["breakdown_count"] = len(struct["breakdowns"])
    flat["vocal_segment_count"] = len(struct["vocal_segments"])
    flat["build_section_count"] = len(struct["build_sections"])
    flat["intro_end"] = struct.get("intro_end")
    flat["outro_start"] = struct.get("outro_start")

    return flat


def to_human_readable(result: AnalysisResult) -> str:
    """
    Format analysis result for human-readable display.

    Args:
        result: Analysis result

    Returns:
        Formatted string
    """
    lines = []
    lines.append(f"{'=' * 60}")
    lines.append(f"Audio Analysis: {result.filename}")
    lines.append(f"{'=' * 60}")
    lines.append(f"Duration: {result.duration_seconds:.1f}s ({_format_time(result.duration_seconds)})")
    lines.append("")

    # DJ Metrics
    dj = result.dj_metrics
    lines.append("DJ METRICS")
    lines.append("-" * 40)
    lines.append(f"  BPM:              {dj.bpm:.1f} (stability: {dj.bpm_stability:.0%})")
    lines.append(f"  Key:              {dj.key} (confidence: {dj.key_confidence:.0%})")
    lines.append(f"  Mix-In Score:     {_bar(dj.mix_in_score)} {dj.mix_in_score:.0%}")
    lines.append(f"  Mix-Out Score:    {_bar(dj.mix_out_score)} {dj.mix_out_score:.0%}")
    lines.append(f"  Frequency Weight: {dj.frequency_weight}")
    lines.append(f"  Groove Type:      {dj.groove_type}")
    lines.append("")

    # Spotify-Style Features
    sp = result.spotify_style
    lines.append("SPOTIFY-STYLE FEATURES")
    lines.append("-" * 40)
    lines.append(f"  Energy:           {_bar(sp.energy)} {sp.energy:.0%}")
    lines.append(f"  Danceability:     {_bar(sp.danceability)} {sp.danceability:.0%}")
    lines.append(f"  Acousticness:     {_bar(sp.acousticness)} {sp.acousticness:.0%}")
    lines.append(f"  Instrumentalness: {_bar(sp.instrumentalness)} {sp.instrumentalness:.0%}")
    lines.append(f"  Valence:          {_bar(sp.valence)} {sp.valence:.0%}")
    lines.append(f"  Liveness:         {_bar(sp.liveness)} {sp.liveness:.0%}")
    lines.append("")

    # Structure
    struct = result.structure
    lines.append("TRACK STRUCTURE")
    lines.append("-" * 40)
    if struct.drops:
        drops_str = ", ".join(_format_time(t) for t in struct.drops)
        lines.append(f"  Drops ({len(struct.drops)}):       {drops_str}")
    else:
        lines.append("  Drops:            None detected")

    if struct.breakdowns:
        lines.append(f"  Breakdowns ({len(struct.breakdowns)}):")
        for start, end in struct.breakdowns[:3]:  # Show max 3
            lines.append(f"                    {_format_time(start)} - {_format_time(end)}")

    if struct.vocal_segments:
        lines.append(f"  Vocal Segments:   {len(struct.vocal_segments)} detected")

    if struct.intro_end:
        lines.append(f"  Intro ends:       {_format_time(struct.intro_end)}")
    if struct.outro_start:
        lines.append(f"  Outro starts:     {_format_time(struct.outro_start)}")

    lines.append(f"{'=' * 60}")

    return "\n".join(lines)


def _bar(value: float, width: int = 20) -> str:
    """Create a text progress bar."""
    filled = int(value * width)
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def _format_time(seconds: float) -> str:
    """Format seconds as MM:SS."""
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins}:{secs:02d}"


def save_json(results: list[AnalysisResult] | AnalysisResult, filepath: str | Path) -> None:
    """
    Save analysis results to JSON file.

    Args:
        results: Single result or list of results
        filepath: Output file path
    """
    path = Path(filepath)

    if isinstance(results, AnalysisResult):
        data = results.model_dump()
    else:
        data = [r.model_dump() for r in results]

    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def save_csv(results: list[AnalysisResult], filepath: str | Path) -> None:
    """
    Save analysis results to CSV file.

    Args:
        results: List of results
        filepath: Output file path
    """
    if not results:
        return

    path = Path(filepath)
    rows = [to_csv_row(r) for r in results]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
