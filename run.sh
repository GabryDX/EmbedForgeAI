#!/bin/bash
set -e  # Exit immediately if a command exits with a non-zero status
# Load environment variables safely from .env file if it exists
if [ -f .env ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line#"${line%%[![:space:]]*}"}"  # Trim leading whitespace
        line="${line%"${line##*[![:space:]]}"}"  # Trim trailing whitespace
        case "$line" in
            \#*|"") continue ;;  # Skip comments and empty lines
            [A-Za-z_][A-Za-z0-9_]*=*)
                key="${line%%=*}"
                val="${line#*=}"
                # Strip optional enclosing quotes
                val="${val%\"}"
                val="${val#\"}"
                val="${val%\'}"
                val="${val#\'}"
                export "$key=$val"
                ;;
        esac
    done < .env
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

