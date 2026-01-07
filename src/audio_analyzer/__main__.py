"""CLI entry point for audio analyzer."""

import sys
from pathlib import Path
from typing import Optional

import click

from audio_analyzer.analysis.pipeline import AudioAnalyzer
from audio_analyzer.output.formatters import to_json, to_human_readable, save_json, save_csv


@click.group()
@click.version_option(version="0.1.0", prog_name="audio-analyzer")
def cli():
    """DJ-oriented audio analyzer using librosa.

    Analyze audio files to extract DJ-relevant features like BPM, key,
    energy, danceability, and track structure.
    """
    pass


@cli.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option(
    "--output", "-o",
    type=click.Choice(["json", "text", "both"]),
    default="text",
    help="Output format"
)
@click.option(
    "--save", "-s",
    type=click.Path(),
    default=None,
    help="Save JSON output to file"
)
@click.option(
    "--no-cache",
    is_flag=True,
    help="Disable feature caching"
)
@click.option(
    "--quiet", "-q",
    is_flag=True,
    help="Suppress progress output"
)
def analyze(filepath: str, output: str, save: Optional[str], no_cache: bool, quiet: bool):
    """Analyze a single audio file.

    Examples:

        audio-analyzer analyze track.mp3

        audio-analyzer analyze track.mp3 --output json

        audio-analyzer analyze track.mp3 --save results.json
    """
    filepath = Path(filepath)

    if not quiet:
        click.echo(f"Analyzing: {filepath.name}")

    # Progress callback
    def progress(stage: str, pct: float):
        if not quiet:
            bar_width = 30
            filled = int(bar_width * pct)
            bar = "█" * filled + "░" * (bar_width - filled)
            click.echo(f"\r  [{bar}] {stage:<25}", nl=False)
            if pct >= 1.0:
                click.echo()

    try:
        analyzer = AudioAnalyzer(use_cache=not no_cache)
        result = analyzer.analyze(filepath, progress_callback=progress)

        # Output results
        if output in ("text", "both"):
            click.echo()
            click.echo(to_human_readable(result))

        if output in ("json", "both"):
            click.echo()
            click.echo(to_json(result))

        # Save to file if requested
        if save:
            save_json(result, save)
            if not quiet:
                click.echo(f"\nSaved to: {save}")

    except FileNotFoundError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Analysis failed: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--output", "-o",
    type=click.Path(),
    default="analysis_results.json",
    help="Output file path"
)
@click.option(
    "--format", "-f",
    type=click.Choice(["json", "csv"]),
    default="json",
    help="Output format"
)
@click.option(
    "--recursive", "-r",
    is_flag=True,
    help="Search subdirectories"
)
@click.option(
    "--no-cache",
    is_flag=True,
    help="Disable feature caching"
)
def batch(directory: str, output: str, format: str, recursive: bool, no_cache: bool):
    """Analyze all audio files in a directory.

    Examples:

        audio-analyzer batch ./music/

        audio-analyzer batch ./music/ --output results.csv --format csv

        audio-analyzer batch ./music/ --recursive
    """
    directory = Path(directory)

    # Find audio files
    extensions = ["*.mp3", "*.wav", "*.flac", "*.ogg", "*.m4a", "*.aac"]
    files = []

    for ext in extensions:
        if recursive:
            files.extend(directory.rglob(ext))
        else:
            files.extend(directory.glob(ext))

    if not files:
        click.echo("No audio files found.", err=True)
        sys.exit(1)

    click.echo(f"Found {len(files)} audio files")

    # Progress callback
    def progress(filename: str, current: int, total: int):
        pct = current / total if total > 0 else 0
        bar_width = 30
        filled = int(bar_width * pct)
        bar = "█" * filled + "░" * (bar_width - filled)
        click.echo(f"\r[{bar}] {current}/{total} {filename[:40]:<40}", nl=False)
        if current >= total:
            click.echo()

    try:
        analyzer = AudioAnalyzer(use_cache=not no_cache)
        results = analyzer.analyze_batch(files, progress_callback=progress)

        # Save results
        output_path = Path(output)
        if format == "json":
            save_json(results, output_path)
        else:
            save_csv(results, output_path)

        click.echo(f"\nAnalyzed {len(results)} files")
        click.echo(f"Results saved to: {output_path}")

    except Exception as e:
        click.echo(f"\nBatch analysis failed: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option(
    "--force", "-f",
    is_flag=True,
    help="Skip confirmation"
)
def clear_cache(force: bool):
    """Clear the feature cache."""
    if not force:
        if not click.confirm("Clear all cached features?"):
            return

    analyzer = AudioAnalyzer()
    count = analyzer.clear_cache()
    click.echo(f"Cleared {count} cache entries")


@cli.command()
@click.argument("filepath", type=click.Path(exists=True))
def info(filepath: str):
    """Show basic info about an audio file without full analysis."""
    import librosa

    filepath = Path(filepath)

    try:
        duration = librosa.get_duration(path=filepath)
        y, sr = librosa.load(filepath, duration=10)  # Load first 10 seconds for quick analysis
        tempo = librosa.feature.tempo(y=y, sr=sr)[0]

        click.echo(f"File:     {filepath.name}")
        click.echo(f"Duration: {int(duration // 60)}:{int(duration % 60):02d}")
        click.echo(f"BPM:      ~{tempo:.0f}")

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument("key1")
@click.argument("key2")
def compatible(key1: str, key2: str):
    """Check if two Camelot keys are compatible for mixing.

    Examples:

        audio-analyzer compatible 8A 8B

        audio-analyzer compatible 11A 12A
    """
    from audio_analyzer.features.harmonic import camelot_compatible, get_compatible_keys

    is_compat = camelot_compatible(key1.upper(), key2.upper())

    if is_compat:
        click.echo(f"✓ {key1.upper()} and {key2.upper()} are compatible for harmonic mixing")
    else:
        click.echo(f"✗ {key1.upper()} and {key2.upper()} are NOT compatible")
        compat_keys = get_compatible_keys(key1.upper())
        click.echo(f"  Keys compatible with {key1.upper()}: {', '.join(compat_keys)}")


def main():
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
