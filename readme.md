# NDV Display (Native-Dimensional Visualizer)

Point cloud visualizer for n-dimensional scatter plot / vector field data using PyQt6 GUI
with Open3D rendering — without explicit dimensionality reduction. Data is observed in native
dimension through animated (2+rest)-D projections via the `datatour` library.

**Current Version:** v3.7.3 (Feb 2026)

---

## Quick Start

```bash
# Windows
m.bat

# Git Bash
./m.sh
```

Both scripts activate the `mursvis_3.12` conda environment and launch the Qt host.
Render clients in WSL are spawned automatically.

If your conda isn't at `d:\development\miniforge3\...`, create a gitignored override:

**`user_conda_path.bat`** (Windows):
```batch
call C:\Users\YourName\miniforge3\condabin\conda.bat activate mursvis_3.12
```
**`user_conda_path.sh`** (Git Bash):
```bash
source /your/path/miniforge3/etc/profile.d/conda.sh && conda activate mursvis_3.12
```

See `docs/env_setup.md` for full installation instructions.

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
| [docs/env_setup.md](docs/env_setup.md) | Installation for Windows, WSL, Mac |
| [docs/file_structure.md](docs/file_structure.md) | All project files explained |
| [docs/datasets.md](docs/datasets.md) | Dataset generator usage and configuration |

---

## Authors

**Mykhailo** — domain expertise, architecture, testing, direction (`Mykhailo.md`)

**Claude** — implementation, refactoring, documentation, debugging (`CLAUDE.md`)

Developed through collaborative programming where both parties contribute as equals.
*See `CLAUDE.md` for the collaboration framework.*
