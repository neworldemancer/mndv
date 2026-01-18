# Transformer MSU Visualizer

Point cloud visualizer for n-dimensional scatter plot data using a PyQt5 GUI with embedded Open3D rendering (offscreen render → captured frames shown in Qt).

## Basic functionality (current)

- Visualizes a **time-series / list of point clouds** (`xyzsc_list`), selectable via an array index slider.
- Renders Open3D **offscreen** and displays frames in a Qt widget.
- Controls:
  - Array navigation (slider)
  - Point size **multiplier** (applied on top of a per-frame base size derived from the `s` column)
  - Background color (RGB sliders)
  - Lighting toggle
  - Show normals toggle
  - Auto-play animation + FPS control
  - Reset view button
  - Generate test data button
- Mouse interaction:
  - Left-drag: rotate
  - Wheel: zoom

## Data format

**XYZSC arrays**: each point has 5 components:

- `x, y, z` — 3D position
- `s` — size
- `c` — color (packed RGB integer: `0xRRGGBB`)

Provide data as a **list of arrays** for animation/time-series visualization.

## Installation

Create a dedicated conda environment (recommended for stability):

```bash
mamba create -n mursvis_3.12 --use-uv python==3.12 numpy pyqt open3d
```

Tested versions (Jan 2026):

- Python 3.14
- NumPy 2.4.1
- Open3D 0.19.0

## Usage

Minimal usage with your own `xyzsc_list`:

```python
from vis_v3 import vis_app

# xyzsc_list: list of (N, 5) arrays: [x, y, z, size, color]
xyzsc_list = [...]

vis_app(xyzsc_list)
```

To run built-in test data:

```bash
python vis_v3.py
```

## Notes / known issues

- Uses Open3D offscreen rendering (`visible=False`) to avoid conflicts with Qt’s event loop (?).
- Resize handling recreates the Open3D window (may be unstable on some setups).
- Camera state is preserved best-effort across frame changes and resizes.

## Known bugs/limitations

- Usable but a bit slow at 50k points. before seemd better (circles w/ same color inctead of squares w/ varying colors?).
- Rotation with mouse is a bit laggy - needs making sure intermediate not yet restored state isn't yet sved a s good
 Scale of arrows changes with point size, but should be calibrated - needs probably 2 separate point clouds.


# run test: python vis_v3.6.test_qt_zmq.py