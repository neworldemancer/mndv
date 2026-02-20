#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/user_conda_path.sh" ]; then
    source "$SCRIPT_DIR/user_conda_path.sh"
else
    source /d/development/miniforge3/etc/profile.d/conda.sh
    conda activate mursvis_3.12
fi
python mndv.py
