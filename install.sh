#!/usr/bin/env bash
# mNDV installer for macOS and Linux (Windows: install.bat).
#   ./install.sh            install / update everything, then run a self-check
# Re-run after every `git pull`.
set -euo pipefail
cd "$(dirname "$0")"

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m!! %s\033[0m\n' "$*"; }

OS=$(uname -s)

# 1. uv (Python + package manager)
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    say "Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# 2. System libraries for Open3D offscreen rendering (+ Qt on desktop Linux)
if [ "$OS" = Darwin ]; then
    # The Open3D 0.20 macOS wheel links /opt/homebrew/opt/libusb (import fails without it)
    if [ ! -e /opt/homebrew/opt/libusb/lib/libusb-1.0.0.dylib ]; then
        if command -v brew >/dev/null; then
            say "Installing libusb (Homebrew, needed by Open3D)"
            brew install libusb
        else
            warn "Open3D needs Homebrew's libusb: install Homebrew (https://brew.sh), run 'brew install libusb', re-run."
        fi
    fi
elif [ "$OS" = Linux ]; then
    # Open3D 0.20 renders headless through Vulkan on Linux (Mesa: GPU drivers + lavapipe software fallback)
    # (the 0.20 Linux wheel also links libusb-1.0, like the macOS one)
    # + libxcb-cursor0 for the Qt UI
    pkgs=(libgomp1 libusb-1.0-0 libegl1 libgl1 libgl1-mesa-dri libvulkan1 mesa-vulkan-drivers libxcb-cursor0)
    if command -v dpkg >/dev/null; then
        missing=(); for p in "${pkgs[@]}"; do dpkg -s "$p" >/dev/null 2>&1 || missing+=("$p"); done
        if [ ${#missing[@]} -gt 0 ]; then
            say "Installing system packages: ${missing[*]} (sudo)"
            sudo apt-get update && sudo apt-get install -y "${missing[@]}"
        fi
    else
        warn "Not a Debian/Ubuntu system: make sure the equivalents of ${pkgs[*]} are installed (OpenMP, EGL/OpenGL, Vulkan, Mesa drivers)."
    fi
fi

# 3. Python environment from pyproject.toml / uv.lock
say "Syncing Python environment (.venv)"
uv sync

# 4. Self-check (Open3D offscreen render + host imports)
say "Self-check"
uv run --no-sync python mndv_check.py --host --render

say "Done."
echo "Start with:  ./mndv.sh"
