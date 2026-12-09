#!/usr/bin/env bash
# Start mNDV on macOS / Linux (render heads run natively). Install first: ./install.sh
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
grep -qi microsoft /proc/version 2>/dev/null && export UV_PROJECT_ENVIRONMENT=.venv-wsl  # never touch Windows' .venv
if [ ! -d "${UV_PROJECT_ENVIRONMENT:-.venv}" ] && [ -f user_conda_path.sh ]; then
    source user_conda_path.sh            # legacy conda setup
    exec python mndv.py "$@"
fi
exec uv run python mndv.py "$@"
