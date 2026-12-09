#!/usr/bin/env bash
# mNDV installer for macOS, Linux and WSL (WSL part is also called by install.bat).
#   ./install.sh            install / update everything, then run a self-check
# Re-run after every `git pull`.
set -euo pipefail
cd "$(dirname "$0")"

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m!! %s\033[0m\n' "$*"; }

IS_WSL=0; grep -qi microsoft /proc/version 2>/dev/null && IS_WSL=1
OS=$(uname -s)

# 1. uv (Python + package manager)
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    say "Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# 2. System libraries for Open3D offscreen rendering (+ Qt on desktop Linux)
if [ "$OS" = Linux ]; then
    pkgs=(libgomp1 libegl1 libgl1 libgl1-mesa-dri)
    [ $IS_WSL = 0 ] && pkgs+=(libxcb-cursor0)
    if command -v dpkg >/dev/null; then
        missing=(); for p in "${pkgs[@]}"; do dpkg -s "$p" >/dev/null 2>&1 || missing+=("$p"); done
        if [ ${#missing[@]} -gt 0 ]; then
            say "Installing system packages: ${missing[*]} (sudo)"
            sudo apt-get update && sudo apt-get install -y "${missing[@]}"
        fi
    else
        warn "Not a Debian/Ubuntu system: make sure the equivalents of ${pkgs[*]} are installed (OpenMP, EGL/OpenGL, Mesa drivers)."
    fi
fi

# 3. WSL specifics: separate env (Windows owns .venv), mount options, GPU hint
if [ $IS_WSL = 1 ]; then
    export UV_PROJECT_ENVIRONMENT=.venv-wsl
    if ! grep -qs metadata /etc/wsl.conf; then
        warn "/etc/wsl.conf has no 'metadata' automount option. If the install or renderers fail, add:"
        printf '    [automount]\n    options = "metadata,umask=22,fmask=11"\n  then run "wsl --shutdown" in Windows and re-run the installer.\n'
    fi
    if [ -d /usr/lib/wsl/lib ]; then
        export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA GALLIUM_DRIVER=d3d12 LIBGL_ALWAYS_SOFTWARE=false
    fi
fi

# 4. Python environment from pyproject.toml / uv.lock
say "Syncing Python environment (${UV_PROJECT_ENVIRONMENT:-.venv})"
uv sync

# 5. Self-check: WSL only renders; macOS/Linux run host + renderers
say "Self-check"
if [ $IS_WSL = 1 ]; then
    uv run --no-sync python mndv_check.py --render
else
    uv run --no-sync python mndv_check.py --host --render
fi

say "Done."
[ $IS_WSL = 1 ] || echo "Start with:  ./mndv.sh"
