#!/bin/bash
set -e

echo "=== Audio Analyzer Environment Setup ==="

# Check Python version
python_version=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Python version: $python_version"

required_version="3.10"
if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "Error: Python 3.10+ required, found $python_version"
    exit 1
fi

# Create virtual environment if not exists
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate

# Upgrade pip
pip install --upgrade pip --quiet

# Install package in development mode
echo "Installing audio-analyzer package..."
pip install -e ".[dev]" --quiet

# Verify installation
echo ""
echo "=== Verifying Installation ==="
python -c "import librosa; print(f'librosa {librosa.__version__}')"
python -c "import numpy; print(f'numpy {numpy.__version__}')"
python -c "import click; print(f'click {click.__version__}')"

# Check if package is importable
if python -c "import audio_analyzer" 2>/dev/null; then
    echo "audio_analyzer package: OK"
else
    echo "audio_analyzer package: Not yet created (expected for initial setup)"
fi

# Run tests if they exist
if [ -d "tests" ] && [ "$(ls -A tests/*.py 2>/dev/null)" ]; then
    echo ""
    echo "=== Running Tests ==="
    pytest tests/ -v --tb=short || true
else
    echo ""
    echo "No tests found yet (tests/ directory empty)"
fi

echo ""
echo "=== Setup Complete ==="
echo "Run 'source .venv/bin/activate' to activate the environment"
echo "Run 'audio-analyzer --help' to see available commands"
