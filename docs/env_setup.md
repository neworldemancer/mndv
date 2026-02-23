# Environment Setup

## Windows (Qt Host)

```bash
# Main visualizer environment (Python 3.12 required — other versions have Open3D issues)
mamba create -n mursvis_3.12 --use-uv python==3.12 numpy pyqt6 open3d pyzmq \
    scikit-learn umap-learn pyyaml
pip install datatour

# PyTorch environment (for FCN/CNN dataset generation only)
mamba create -n mursvis_3.14 --use-uv python==3.14 numpy
mamba activate mursvis_3.14
pip install torch torchvision
mamba deactivate
```

Environments live in `d:\development\anaconda3\envs\` (default) or your conda root.

## WSL (Render Clients)

```bash
# Install system deps if needed
sudo apt-get update && sudo apt-get install -y libgomp1

# Set correct WSL mount permissions (edit /etc/wsl.conf):
sudo nano /etc/wsl.conf
# Add:
# [automount]
# options = "metadata,umask=22,fmask=11"

# Install uv if not present
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync project environment (run from project directory)
cd /mnt/d/development/Transformer_MSU_scripts
uv sync
```

## Machine-Local Conda Path Override

`m.bat` and `m.sh` use a default conda path (`d:\development\miniforge3\...`).
If your conda lives elsewhere, create a **gitignored** override file:

**Windows — `user_conda_path.bat`:**
```batch
call C:\Users\YourName\miniforge3\condabin\conda.bat activate mursvis_3.12
```

**Git Bash — `user_conda_path.sh`:**
```bash
source /your/path/miniforge3/etc/profile.d/conda.sh
conda activate mursvis_3.12
```

These files are in `.gitignore` and never committed.

## Tested Versions (Jan–Feb 2026)

| Package | Version |
|---------|---------|
| Python | 3.12 |
| NumPy | 2.4.1 |
| Open3D | 0.19.0 |
| PyQt6 | 6.x |
| pyzmq | 26.x |

## Mac / Linux Notes

- Host application should run with minor adjustments (`python3` instead of `python`)
- Render clients can run natively (no WSL needed)
- WSL IP detection is skipped; host binds to `127.0.0.1`
