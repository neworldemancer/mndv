#!/usr/bin/env bash
set -euo pipefail

ID="$1"
WIDTH="$2"
HEIGHT="$3"
HOST="${4:-172.19.208.1}"  # Default fallback if not provided

#cd /mnt/d/development/Transformer_MSU_scripts
pushd $(dirname "$0") >/dev/null

echo $HOME
echo $(dirname "$0")

source $HOME/.local/bin/env
uv run python vis_v3.6.cli_zmq.py \
  --id "$ID" \
  --width "$WIDTH" \
  --height "$HEIGHT" \
  --host "$HOST"

popd >/dev/null
