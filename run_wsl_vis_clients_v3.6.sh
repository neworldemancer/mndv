#!/usr/bin/env bash
set -euo pipefail

ID="$1"
WIDTH="$2"
HEIGHT="$3"
HOST="${4:-}"  # Empty if not provided

pushd $(dirname "$0") >/dev/null

if [ -z "$HOST" ]; then
  # No IP provided - run locally with 127.0.0.1
  HOST="127.0.0.1"
  echo "Running locally with HOST=$HOST"
  python vis_v3.6.cli_zmq.py \
    --id "$ID" \
    --width "$WIDTH" \
    --height "$HEIGHT" \
    --host "$HOST"
else
  # IP provided - run via uv (WSL mode)
  echo "Running via uv with HOST=$HOST"
  source $HOME/.local/bin/env
  uv run python vis_v3.6.cli_zmq.py \
    --id "$ID" \
    --width "$WIDTH" \
    --height "$HEIGHT" \
    --host "$HOST"
fi

popd >/dev/null
