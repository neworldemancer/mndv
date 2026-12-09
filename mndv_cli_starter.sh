#!/usr/bin/env bash
# Start one Open3D render head inside WSL. Spawned by mndv.py on Windows.
# Usage: mndv_cli_starter.sh <id> <width> <height> [host] [port]
set -euo pipefail
cd "$(dirname "$0")"

ID="$1"; WIDTH="$2"; HEIGHT="$3"
HOST="${4:-127.0.0.1}"
PORT="${5:-5555}"

PY=.venv-wsl/bin/python
if [ ! -x "$PY" ]; then
    echo "Render environment $PWD/.venv-wsl missing: run install.bat (Windows) first." >&2
    exit 1
fi

if [ -d /usr/lib/wsl/lib ]; then
  # Prefer the (NVIDIA) GPU through Mesa's D3D12 driver in WSL
  export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
  export GALLIUM_DRIVER=d3d12
  export LIBGL_ALWAYS_SOFTWARE=false
fi

echo "Starting head $ID -> $HOST:$PORT"
exec "$PY" mndv_cli.py --id "$ID" --width "$WIDTH" --height "$HEIGHT" --host "$HOST" --port "$PORT"
