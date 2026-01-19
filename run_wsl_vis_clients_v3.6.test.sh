#!/usr/bin/env bash
set -euo pipefail

ID="$1"
WIDTH="$2"
HEIGHT="$3"

#cd /mnt/d/development/Transformer_MSU_scripts
pushd $(dirname "$0") >/dev/null

echo $HOME
echo $(dirname "$0")

source $HOME/.local/bin/env
uv run python vis_v3.6.test_cli_zmq.py \
  --id "$ID" \
  --width "$WIDTH" \
  --height "$HEIGHT"

popd >/dev/null
  