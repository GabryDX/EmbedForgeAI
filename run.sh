#!/bin/bash
set -e  # Exit immediately if a command exits with a non-zero status
# Load environment variables from .env file if it exists
if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

# Activate virtual environment
if [ -f .venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate || { echo "Failed to activate virtual environment (.venv)"; exit 1; }
elif [ -f venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source venv/bin/activate || { echo "Failed to activate virtual environment (venv)"; exit 1; }
fi

# Select python interpreter portably
if command -v python &>/dev/null; then
    PYTHON_CMD="python"
elif command -v python3 &>/dev/null; then
    PYTHON_CMD="python3"
else
    echo "Error: Python interpreter not found. Please install Python 3.10+."
    exit 1
fi

"$PYTHON_CMD" main.py

