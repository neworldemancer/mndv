# NDV Display (Native-Dimensional Visualizer)

Point cloud visualizer for n-dimensional scatter plot / vector field data using PyQt6 GUI
with Open3D rendering — without explicit dimensionality reduction. Data is observed in native
dimension through animated (2+rest)-D projections via the `datatour` library.

**Current Version:** v3.7.16 (Dec 2026)

---

## Installation

One installer per OS. It installs [uv](https://docs.astral.sh/uv/) (a Python + package manager) if needed,
creates a self-contained environment from `pyproject.toml` / `uv.lock`, and finishes with a self-check.
No conda or system Python required. Re-run it after every `git pull`.

### Windows 10/11

The UI runs on Windows; the Open3D render heads run in **WSL** (Open3D's offscreen renderer is Linux-only).

1. Have WSL with Ubuntu. If you don't: in an *administrator* terminal run `wsl --install -d Ubuntu-24.04`,
   reboot, and open "Ubuntu" once to create your Linux user.
2. Clone and install (cmd or PowerShell):
   ```bat
   git clone https://github.com/neworldemancer/mndv.git
   cd mndv
   install.bat
   ```
3. Run: `mndv.bat`

### macOS / Linux

Everything runs natively, no WSL involved.

```bash
git clone https://github.com/neworldemancer/mndv.git
cd mndv
./install.sh      # Debian/Ubuntu: may ask for sudo to apt-install OpenGL/EGL libraries
./mndv.sh
```

The installer must end with `all checks passed`. If it doesn't, see
[docs/env_setup.md](docs/env_setup.md#troubleshooting).

More details in **[docs/env_setup.md](docs/env_setup.md)**: what the installers do, manual setup with uv,
the Windows/WSL environment layout, and the optional PyTorch environment for FCN/CNN dataset generation.

### First steps

Data tab → **Generate Examples** builds a few canonical n-D shapes into `datasets/`; then **Load** one.
Or set the number of heads and press **Test** for random data.

---

## Usage

1. Set number of heads (0–16) and points in the **Data** tab
2. Click **Test** to spawn clients and generate test data
3. Clients connect and render automatically into viewports
4. Adjust camera, rendering quality, color/norm modes in the UI tabs
5. Load your own data via **Load** (point to a directory with `nd.pkl`)
6. Set heads to **0** + **Test** to destroy all clients

### Loading Your Own Data

```python
from mndv_data import create_nd_data, save_nd_data
import numpy as np

points = np.random.randn(1000, 10)          # 1000 points in 10D
labels = {'cluster': np.random.randint(0, 5, 1000)}
data = create_nd_data([points], labels=labels)
save_nd_data('my_data.pkl', data)
```

See `docs/data_format.md` for full format reference.

---

## Versions

| Version | Date | Highlights |
|---------|------|------------|
| v3.7.16 | Dec 2026 | Internal: modular host/display/render packages, smoke + end-to-end tests |
| v3.7.15 | Dec 2026 | One-script install per OS (uv), native render heads on macOS/Linux |
| v3.7.14 | Jun 2026 | Stereo parallax, Generate Examples |
| v3.7.3 | Feb 2026 | ZMQ thread-safety, client ID fix, first-render fix |
| v3.7.2 | Feb 2026 | Code modularization, common zoom, bug fixes |
| v3.7.1 | Feb 2026 | Structured datasets, display clients, improved UX |
| v3.7 | Feb 2026 | N-dimensional visualization via datatour projections |
| v3.6.1 | Jan 2026 | Dynamic heads, auto WSL IP, rendering options |
| v3.6 | Jan 2026 | ZMQ client-server architecture |

See `CHANGELOG.md` for full history.

---

## Documentation

| Doc | Contents |
|-----|----------|
| [docs/architecture.md](docs/architecture.md) | System diagram, data flow, design decisions |
| [docs/zmq_protocol.md](docs/zmq_protocol.md) | ZMQ command/response reference |
| [docs/data_format.md](docs/data_format.md) | Frame, Nd data, and samples pickle formats |
| [docs/env_setup.md](docs/env_setup.md) | Installation details, manual setup, troubleshooting |
| [docs/file_structure.md](docs/file_structure.md) | All project files explained |
| [docs/datasets.md](docs/datasets.md) | Dataset generator usage and configuration |

---

## Authors

**Mykhailo** — domain expertise, architecture, testing, direction (`Mykhailo.md`)

**Claude** — implementation, refactoring, documentation, debugging (`CLAUDE.md`)

Developed through collaborative programming where both parties contribute as equals.
*See `CLAUDE.md` for the collaboration framework.*
