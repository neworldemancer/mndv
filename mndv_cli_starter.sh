#!/usr/bin/env bash
set -euo pipefail

ID="$1"
WIDTH="$2"
HEIGHT="$3"
HOST="${4:-}"  # Empty if not provided
PORT="${5:-5555}"  # Default port if not provided

pushd $(dirname "$0") >/dev/null

if [ -z "$HOST" ]; then
  # No IP provided - run locally with 127.0.0.1
  HOST="127.0.0.1"
  echo "Running locally with HOST=$HOST PORT=$PORT"
  python mndv_cli.py \
    --id "$ID" \
    --width "$WIDTH" \
    --height "$HEIGHT" \
    --host "$HOST" \
    --port "$PORT"
else
  # IP provided - run via uv (WSL mode)
  echo "Running via uv with HOST=$HOST PORT=$PORT"
  source $HOME/.local/bin/env

  if [ -d "/usr/lib/wsl/lib" ]; then
    # Hardware-specific optimization for NVIDIA GPUs in WSL
    export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
    export GALLIUM_DRIVER=d3d12
    export LIBGL_ALWAYS_SOFTWARE=false
  fi

  uv run python mndv_cli.py \
    --id "$ID" \
    --width "$WIDTH" \
    --height "$HEIGHT" \
    --host "$HOST" \
    --port "$PORT"
fi

popd >/dev/null
