#!/usr/bin/env bash
# Start mNDV on macOS / Linux. Install first: ./install.sh
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
if [ ! -d .venv ] && [ -f user_conda_path.sh ]; then
    source user_conda_path.sh            # legacy conda setup
    exec python mndv.py "$@"
fi
exec uv run python mndv.py "$@"
