#!/bin/bash

# Exit on error
set -e

echo "Starting setup for Diffusion Policy..."

# 1. Install uv if not found
if ! command -v uv &> /dev/null
then
    echo "uv not found, installing..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # Source the cargo env to make uv available in current session
    source $HOME/.cargo/env
else
    echo "uv already installed."
fi

# 2. Setup virtual environment and install requirements
echo "Syncing environment and installing dependencies..."
uv sync

echo "--------------------------------------------------"
echo "Setup complete!"
echo "To activate the environment, run: source .venv/bin/activate"
echo "Or use: uv run <script.py>"
echo "--------------------------------------------------"
