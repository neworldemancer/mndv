"""
NDV Display is built as a Qt ZMQ Host for Open3D based Render Clients.

Acts as ZMQ ROUTER server on port 5555.
Spawns Open3D render-head processes (local, all platforms) and manages the viewport grid.
"""

import html
import sys
import time
import subprocess
import math
import argparse
import logging

import numpy as np
import pathlib as pl
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QGridLayout, QLabel, QPushButton,
                             QSlider, QGroupBox, QCheckBox, QComboBox, QTabWidget,
                             QLineEdit, QFileDialog, QSizePolicy, QDialog,
                             QListWidget, QListWidgetItem, QDialogButtonBox,
                             QSpinBox, QFormLayout, QFrame, QScrollArea)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage, QIntValidator, QIcon

import yaml
import mndv_data as nd_data
import traceback

from mndv_utils import ThrottledSender, AutoFPSController
from mndv_widgets import SliderWidget
from mndv_zmq import ZMQHostThread


def load_config(config_path=None):
    """Load MNDV configuration from YAML file.

    Args:
        config_path: Path to config file. If None, looks for mndv_config.yml
                     in the same directory as this script.

    Returns:
        Config dict with defaults for missing values.
    """
    defaults = {
        'displays': {
            'image_viewer': {'enabled': True, 'size': [320, 450]}
        },
        'zmq': {
            'default_port': 5555,
            'port_retry_count': 1000,
            'poll_timeout_ms': 100
        },
        'rendering': {
            'default_point_size': 30,
            'default_background': [0.1, 0.1, 0.15],
            'throttle_ms': 50,
            'resize_debounce_ms': 200
        },
        'animation': {'default_fps': 30, 'auto_fps': False},
        'projection': {'n_rotations': 5, 'n_steps': 30},
        'client': {
            'poll_timeout_ms': 1000,
            'log_interval_s': 2,
            'render_times_cache': 10
        }
    }

    if config_path is None:
        config_path = pl.Path(__file__).parent / 'mndv_config.yml'

    if pl.Path(config_path).exists():
        try:
            with open(config_path, 'r') as f:
                loaded = yaml.safe_load(f) or {}
            # Merge with defaults
            for key, value in loaded.items():
                if isinstance(value, dict) and key in defaults:
                    defaults[key].update(value)
                else:
                    defaults[key] = value
        except Exception as e:
            log.warning(f"Error loading config: {e}, using defaults")

    return defaults


def setup_logger():
    """Setup file+stdout logger for the host."""
    log_dir = pl.Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / "host.log"

    logger = logging.getLogger("host")
    logger.setLevel(logging.DEBUG)

    # File handler
    fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    fh.setLevel(logging.DEBUG)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter(
        '%(asctime)s.%(msecs)03d [HOST] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


# Global logger - initialized in main()
log = None


# Import centralized constants
from mndv_constants import (
    APP_VERSION, DEFAULT_PORT, DEFAULT_BACKGROUND,
    POINT_SIZE_SLIDER, FIELD_SCALE_SLIDER, FIELD_COLOR_SLIDER, FIELD_LINE_WIDTH_SLIDER,
    PARALLAX_SLIDER,
    FRAME_INDEX_THROTTLE_MS, DEFAULT_N_POINTS,
    CHARGE_SLIDER_MIN, CHARGE_SLIDER_MAX, CHARGE_SLIDER_DIVISOR,
)

N_POINTS = DEFAULT_N_POINTS

SCRIPT_DIR = pl.Path(__file__).parent.resolve()
LOG_DIR = SCRIPT_DIR / "logs"


def _child_output(name):
    """Open logs/<name>.out for a child's stdout+stderr (keeps the host terminal quiet).

    Catches what the child's own logger can't: native warnings, crashes, startup errors.
    The caller closes its handle right after Popen (the child keeps its own copy).
    """
    LOG_DIR.mkdir(exist_ok=True)
    return open(LOG_DIR / f"{name}.out", 'w', encoding='utf-8', errors='replace')


def _read_child_output(proc, tail=4000):
    """Last part of a child's .out file (see _child_output)."""
    try:
        return pl.Path(proc.out_path).read_text(encoding='utf-8', errors='replace')[-tail:]
    except Exception as e:
        return f"<no output: {e}>"

# Datasets directory (relative to script)
DATASETS_DIR = pl.Path(__file__).parent / 'datasets'


class BatchChoiceDialog(QDialog):
    """Modal dialog to pick one batch sub-dataset from a batch container.

    A "batch container" is `<name>/` with no `nd.pkl` but one or more
    `bNNN/` children that each contain `nd.pkl` (see
    `docs/data_format.md` § Batch container).
    """

    def __init__(self, container_dir, batch_paths, parent=None):
        super().__init__(parent)
        self.container_dir = container_dir
        self.batch_paths = batch_paths
        self.selected_path = None

        self.setWindowTitle(f"Select Batch — {container_dir.name}")
        self.setMinimumWidth(420)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            f"<b>{self.container_dir.name}</b> is a batch container with "
            f"{len(self.batch_paths)} sub-datasets.\nPick one to load:"
        ))

        self.batch_list = QListWidget()
        for p in self.batch_paths:
            item = QListWidgetItem(p.name)
            item.setData(Qt.ItemDataRole.UserRole, p)
            self.batch_list.addItem(item)
        if self.batch_paths:
            self.batch_list.setCurrentRow(0)
        self.batch_list.itemDoubleClicked.connect(lambda _i: self._on_load())
        layout.addWidget(self.batch_list)

        btn_row = QHBoxLayout()
        load_btn = QPushButton("Load")
        load_btn.clicked.connect(self._on_load)
        btn_row.addWidget(load_btn)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        layout.addLayout(btn_row)

    def _on_load(self):
        item = self.batch_list.currentItem()
        if item is None:
            return
        self.selected_path = item.data(Qt.ItemDataRole.UserRole)
        self.accept()


def _fmt_seconds(s):
    """Rough duration for the UI: '~8 s', '~2 min'."""
    return f"~{max(1, round(s))} s" if s < 90 else f"~{round(s / 60)} min"


def nn_example_names(n_dims):
    """Datasets generate_datasets.py --dims n_dims creates from datasets_config.yml:
    {dataset}z_{model type key}{n_dims}, e.g. mnistz_fcn10 (see override_model_dims)."""
    import re
    try:
        with open(SCRIPT_DIR / 'datasets_config.yml', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
    except OSError:
        return []
    on = lambda d: [k for k, v in (d or {}).items() if (v or {}).get('enabled', True)]
    return [f"{ds}z_{re.sub(r'[0-9]+$', '', m)}{n_dims}" for ds in on(cfg.get('datasets')) for m in on(cfg.get('models'))]


class ExamplesDialog(QDialog):
    """Modal chooser for Generate Examples. Examples are always 1 head; geometric shapes are built
    at 3D, 4D, 5D plus one extra dimension set here (independent of the Data tab's Dims), which
    also sets the MNIST-UMAP and neural-network embedding dimension. One checkbox per family, with
    the datasets it creates, already-generated ones struck through, and a rough time estimate.
    Synthetic shapes are on by default; MNIST and the neural-network embeddings are opt-in."""

    NN_KEY = 'nn'
    DEFAULT_EXTRA_DIM = 10

    def __init__(self, n_points, n_rot, n_steps, parent=None):
        super().__init__(parent)
        import example_datasets
        self._ex = example_datasets
        self._n_points, self._n_rot, self._n_steps = n_points, n_rot, n_steps
        self.setWindowTitle("Generate Examples")
        self.setMinimumWidth(540)
        self._rows = {}           # key -> dict(cb, info, est, label, fixed)
        layout = QVBoxLayout(self)

        hdr = QLabel("Examples are single-head (use <i>Load as stereo</i> for a stereo pair). Geometric shapes "
                     "are built at <b>3D, 4D, 5D</b> and the extra dimension below; it also sets the MNIST-UMAP "
                     f"and neural-network embedding dimension. Points {n_points} and frames {n_rot} × {n_steps} "
                     "come from the Data tab. Existing datasets are skipped. Times are rough (fast desktop).")
        hdr.setWordWrap(True)
        layout.addWidget(hdr)

        dim_row = QHBoxLayout()
        dim_row.addWidget(QLabel("Extra dimension:"))
        self.dim_input = QLineEdit(str(self.DEFAULT_EXTRA_DIM))
        self.dim_input.setValidator(QIntValidator(3, 64))
        self.dim_input.setFixedWidth(50)
        self.dim_input.textChanged.connect(self._refresh)
        dim_row.addWidget(self.dim_input)
        dim_row.addStretch()
        layout.addLayout(dim_row)

        groups = [("Synthetic shapes", [k for k, v in example_datasets.EXAMPLES.items() if v['default']]),
                  ("Real data (optional)", [k for k, v in example_datasets.EXAMPLES.items() if not v['default']])]
        for title, keys in groups:
            box = QGroupBox(title)
            bl = QVBoxLayout(box)
            for key in keys:
                meta = example_datasets.EXAMPLES[key]
                self._add_row(bl, key, meta['label'], meta['default'])
            layout.addWidget(box)

        nn_box = QGroupBox("Neural-network embeddings (optional)")
        self._add_row(QVBoxLayout(nn_box), self.NN_KEY, "MNIST + Fashion-MNIST × PCA / UMAP / FCN / CNN", False)
        layout.addWidget(nn_box)

        self._total = QLabel()
        layout.addWidget(self._total)
        buttons = QDialogButtonBox()
        buttons.addButton("Generate", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._refresh()

    def _add_row(self, layout, key, label, default):
        cb = QCheckBox()
        cb.setChecked(default)
        cb.toggled.connect(self._update_total)
        info = QLabel()
        info.setWordWrap(True)
        info.setContentsMargins(22, 0, 0, 4)
        layout.addWidget(cb)
        layout.addWidget(info)
        self._rows[key] = {'cb': cb, 'info': info, 'label': label, 'est': 0.0}

    def extra_dim(self):
        try:
            return min(64, max(3, int(self.dim_input.text())))
        except ValueError:
            return self.DEFAULT_EXTRA_DIM

    def _set_row(self, key, dims_text, names, existing, est_s, note):
        row = self._rows[key]
        missing = [n for n in names if n not in existing]
        suffix = ("  (already generated)" if names and not missing else
                  f"  {_fmt_seconds(est_s)}" if est_s is not None else "  (takes a while)")
        row['cb'].setText(f"{row['label']} — {dims_text}{suffix}")
        row['cb'].setEnabled(bool(missing))
        if not missing:
            row['cb'].setChecked(False)
        row['est'] = est_s or 0.0
        detail = ", ".join(f"<s>{n}</s>" if n in existing else n for n in names)
        row['info'].setText(f"<span style='color:gray'>{detail}{'<br>' if detail and note else ''}{note}</span>")

    def _refresh(self):
        d = self.extra_dim()
        for p in self._ex.example_plan(DATASETS_DIR, d, self._n_points, self._n_rot, self._n_steps):
            self._set_row(p['key'], ", ".join(f"{x}D" for x in p['dims']), p['datasets'], p['existing'],
                          p['est_s'], p['note'])
        nn_names = nn_example_names(d)
        self._set_row(self.NN_KEY, f"{d}D", nn_names, [n for n in nn_names if (DATASETS_DIR / n).exists()], None,
                      "Runs generate_datasets.py in the background (progress in the terminal and "
                      "logs/generate_datasets_*.log). First use creates separate envs: PyTorch (envs/torch, "
                      "~4 GB download) and UMAP (envs/umap, ~350 MB). <b>Takes a while</b>: ~15 min with a fast "
                      "NVIDIA GPU once the envs exist (each network trains ~2 min), much longer on CPU.")
        self._update_total()

    def _update_total(self):
        t = sum(r['est'] for k, r in self._rows.items() if k != self.NN_KEY and r['cb'].isChecked())
        nn = self._rows[self.NN_KEY]['cb'].isChecked()
        self._total.setText(f"<b>Estimated: {_fmt_seconds(t)}</b>"
                            + (" + neural-network embeddings in the background (a while)" if nn else ""))

    def selected_examples(self):
        """Catalog keys for example_datasets.generate_example_datasets (NN excluded)."""
        return [k for k, r in self._rows.items() if k != self.NN_KEY and r['cb'].isChecked()]

    def nn_selected(self):
        return self._rows[self.NN_KEY]['cb'].isChecked()


class DatasetDialog(QDialog):
    """Modal dialog for dataset frame selection/generation."""

    def __init__(self, ds_dir, frames_info, n_heads=1, parent=None):
        """Initialize dialog.

        Args:
            ds_dir: Path to dataset directory
            frames_info: Dict of frames_id -> {n_rot, n_steps, n_heads}
            n_heads: Number of heads in the dataset (stereo offered only for 1)
            parent: Parent widget
        """
        super().__init__(parent)
        self.ds_dir = ds_dir
        self.frames_info = frames_info
        self.n_heads = n_heads
        self.selected_frames_id = None
        self.selected_n_rot = None
        self.selected_n_steps = None
        self.generate_new = False
        self.stereo = False

        self.setWindowTitle("Select Frame Configuration")
        self.setMinimumWidth(400)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # Existing configurations list
        if self.frames_info:
            list_group = QGroupBox("Existing Configurations")
            list_layout = QVBoxLayout(list_group)

            self.config_list = QListWidget()
            for fid, info in sorted(self.frames_info.items()):
                n_rot = info['n_rot']
                n_steps = info['n_steps']
                n_heads = info.get('n_heads', '?')
                n_frames = n_rot * n_steps
                item = QListWidgetItem(
                    f"#{fid}: {n_rot} rotations x {n_steps} steps = {n_frames} frames (heads: {n_heads})"
                )
                item.setData(Qt.ItemDataRole.UserRole, fid)
                self.config_list.addItem(item)

            self.config_list.itemDoubleClicked.connect(self._on_item_double_clicked)
            list_layout.addWidget(self.config_list)

            load_btn = QPushButton("Load Selected")
            load_btn.clicked.connect(self._on_load_selected)
            list_layout.addWidget(load_btn)

            layout.addWidget(list_group)

        # Separator
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(separator)

        # Generate new configuration
        gen_group = QGroupBox("Generate New Configuration")
        gen_layout = QFormLayout(gen_group)

        self.n_rot_spin = QSpinBox()
        self.n_rot_spin.setRange(1, 100)
        self.n_rot_spin.setValue(10)
        gen_layout.addRow("Rotations:", self.n_rot_spin)

        self.n_steps_spin = QSpinBox()
        self.n_steps_spin.setRange(1, 360)
        self.n_steps_spin.setValue(180)
        gen_layout.addRow("Steps per rotation:", self.n_steps_spin)

        # Preview total frames
        self.frames_preview = QLabel("= 1800 frames")
        gen_layout.addRow("Total:", self.frames_preview)

        self.n_rot_spin.valueChanged.connect(self._update_frames_preview)
        self.n_steps_spin.valueChanged.connect(self._update_frames_preview)

        generate_btn = QPushButton("Generate")
        generate_btn.clicked.connect(self._on_generate)
        gen_layout.addRow(generate_btn)

        layout.addWidget(gen_group)

        # Stereo option — only meaningful for a single-head dataset.
        self.stereo_checkbox = QCheckBox("Load as stereo (1→2 heads, depth parallax)")
        self.stereo_checkbox.setEnabled(self.n_heads == 1)
        if self.n_heads != 1:
            self.stereo_checkbox.setToolTip("Stereo is available only for single-head datasets")
        layout.addWidget(self.stereo_checkbox)

        # Cancel button
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(cancel_btn)

    def _update_frames_preview(self):
        n_rot = self.n_rot_spin.value()
        n_steps = self.n_steps_spin.value()
        total = n_rot * n_steps
        self.frames_preview.setText(f"= {total} frames")

    def _on_item_double_clicked(self, item):
        self._on_load_selected()

    def _on_load_selected(self):
        if not hasattr(self, 'config_list') or not self.config_list.currentItem():
            return

        fid = self.config_list.currentItem().data(Qt.ItemDataRole.UserRole)
        info = self.frames_info[fid]

        self.selected_frames_id = fid
        self.selected_n_rot = info['n_rot']
        self.selected_n_steps = info['n_steps']
        self.generate_new = False
        self.stereo = self.stereo_checkbox.isChecked()
        self.accept()

    def _on_generate(self):
        self.selected_n_rot = self.n_rot_spin.value()
        self.selected_n_steps = self.n_steps_spin.value()

        # Check if this config already exists
        existing_id = nd_data.find_matching_frames_id(
            self.frames_info, self.selected_n_rot, self.selected_n_steps
        )
        if existing_id is not None:
            self.selected_frames_id = existing_id
            self.generate_new = False
        else:
            self.selected_frames_id = nd_data.get_next_frames_id(self.frames_info)
            self.generate_new = True

        self.stereo = self.stereo_checkbox.isChecked()
        self.accept()

    def get_result(self):
        """Get dialog result.

        Returns:
            Tuple of (frames_id, n_rot, n_steps, generate_new, stereo)
            or None if cancelled
        """
        if self.result() == QDialog.DialogCode.Accepted:
            return (self.selected_frames_id, self.selected_n_rot,
                    self.selected_n_steps, self.generate_new, self.stereo)
        return None


class ViewportWidget(QLabel):
    """Widget for displaying rendered images from a client."""

    hover_entered = pyqtSignal(int)  # emits client_id when mouse enters
    hover_left = pyqtSignal(int)     # emits client_id when mouse leaves
    double_clicked = pyqtSignal(int) # emits client_id on left double-click

    def __init__(self, client_id, config=None, parent=None):
        super().__init__(parent)
        self.client_id = client_id
        self.config = config or {}

        # Config values with defaults
        render_config = self.config.get('rendering', {})
        self._resize_debounce_ms = render_config.get('resize_debounce_ms', 200)
        self._render_throttle_ms = render_config.get('throttle_ms', 50)

        self.setMinimumSize(300, 225)
        self.setStyleSheet("border: 1px solid gray; background-color: #1a1a1a;")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setScaledContents(True)

        # Camera state
        self.camera_distance = 6.0
        self.camera_azimuth = 0.0
        self.camera_elevation = 0.0
        self.camera_center = [0.0, 0.0, 0.0]  # Pan target (x, y, z)

        # Mouse
        self.last_mouse_pos = None
        self.setMouseTracking(True)

        # Render timing
        self.last_render_ms = 0.0

        # Callback for sending commands
        self.send_command = None
        self.on_scale_changed = None  # Callback for sync scale

        # Current size
        self.render_width = 506
        self.render_height = 431

        # Resize debouncing
        self._resize_timer = QTimer()
        self._resize_timer.setSingleShot(True)
        self._resize_timer.timeout.connect(self._do_resize)
        self._pending_width = self.render_width
        self._pending_height = self.render_height

        # Render throttling - max one render in flight at a time
        self._render_timer = QTimer()
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._do_render)
        self._render_pending = False
        self._render_in_flight = False  # True while waiting for render response

        # Camera throttling - defer sending until render
        self._camera_dirty = False

    def set_image(self, img_bytes, shape, render_ms):
        """Set image from bytes."""
        self._render_in_flight = False  # Render complete

        # If we had pending requests while waiting, trigger catch-up
        if self._render_pending:
            self._render_pending = False
            self._render_timer.start(1)  # Near-immediate retry

        self.last_render_ms = render_ms

        dtype = np.uint8
        img = np.frombuffer(img_bytes, dtype=dtype).reshape(shape)

        height, width = img.shape[:2]
        if len(img.shape) == 3:
            if img.shape[2] == 3:
                bytes_per_line = width * 3
                q_image = QImage(img.data, width, height, bytes_per_line,
                                 QImage.Format.Format_RGB888)
            elif img.shape[2] == 4:
                bytes_per_line = width * 4
                q_image = QImage(img.data, width, height, bytes_per_line,
                                 QImage.Format.Format_RGBA8888)
            else:
                return

            pixmap = QPixmap.fromImage(q_image)
            self.setPixmap(pixmap)

    def request_render(self, immediate=False):
        """Request render from client (max one render in flight at a time)."""
        if self._render_in_flight:
            # Previous render not done - schedule retry
            if not self._render_pending:
                self._render_pending = True
                self._render_timer.start(self._render_throttle_ms)
            return

        if immediate:
            self._do_render()
            return

        # No render in flight - can send immediately
        self._do_render()

    def _do_render(self):
        """Actually send render request."""
        self._render_pending = False
        if self._render_in_flight:
            # Still waiting for previous render - reschedule
            self._render_pending = True
            self._render_timer.start(self._render_throttle_ms)
            return
        self._render_in_flight = True
        if self.send_command:
            # Send camera update if dirty (bundled with render)
            if self._camera_dirty:
                self.send_command(self.client_id, {
                    'cmd': 'SET_CAMERA',
                    'distance': self.camera_distance,
                    'azimuth': self.camera_azimuth,
                    'elevation': self.camera_elevation,
                    'center': self.camera_center
                })
                self._camera_dirty = False
            self.send_command(self.client_id, {'cmd': 'RENDER'})

    def mousePressEvent(self, event):
        self.last_mouse_pos = (event.position().x(), event.position().y())

        # Middle-click: query point at cursor
        if event.button() == Qt.MouseButton.MiddleButton:
            x = int(event.position().x())
            y = int(event.position().y())
            # Scale to render coordinates (widget may be scaled)
            scale_x = self.render_width / self.width() if self.width() > 0 else 1
            scale_y = self.render_height / self.height() if self.height() > 0 else 1
            render_x = int(x * scale_x)
            render_y = int(y * scale_y)
            self._query_point_at(render_x, render_y)

    def mouseMoveEvent(self, event):
        if self.last_mouse_pos is None:
            self.last_mouse_pos = (event.position().x(), event.position().y())
            return

        if event.buttons() & Qt.MouseButton.LeftButton:
            # Rotate camera (orbit)
            dx = event.position().x() - self.last_mouse_pos[0]
            dy = event.position().y() - self.last_mouse_pos[1]

            self.camera_azimuth -= dx * 0.5
            self.camera_elevation += dy * 0.5
            self.camera_elevation = np.clip(self.camera_elevation, -89.999, 89.999)

            self._camera_dirty = True
            self.request_render()

        elif event.buttons() & Qt.MouseButton.RightButton:
            # Pan camera (move center)
            dx = event.position().x() - self.last_mouse_pos[0]
            dy = event.position().y() - self.last_mouse_pos[1]

            # Scale pan by distance for consistent feel
            pan_scale = self.camera_distance * 0.002

            # Calculate pan in camera-relative coordinates
            azimuth_rad = np.radians(self.camera_azimuth)
            # Right vector (perpendicular to view direction in XZ plane)
            right_x = np.cos(azimuth_rad)
            right_z = -np.sin(azimuth_rad)
            # Up is always Y
            self.camera_center[0] -= dx * pan_scale * right_x
            self.camera_center[2] -= dx * pan_scale * right_z
            self.camera_center[1] += dy * pan_scale

            self._camera_dirty = True
            self.request_render()

        self.last_mouse_pos = (event.position().x(), event.position().y())

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta > 0:
            self.camera_distance *= 0.9
        else:
            self.camera_distance *= 1.1
        self.camera_distance = np.clip(self.camera_distance, 1e-5, 1e5)

        self._camera_dirty = True
        self.request_render()

        if self.on_scale_changed:
            self.on_scale_changed(self.client_id, self.camera_distance)

    def enterEvent(self, event):
        self.hover_entered.emit(self.client_id)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.hover_left.emit(self.client_id)
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event):
        # Only left double-click maximizes/restores; other buttons fall through
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit(self.client_id)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event):
        """Handle resize - debounce and notify client."""
        super().resizeEvent(event)

        new_width = max(50, event.size().width())
        new_height = max(50, event.size().height())

        if new_width != self.render_width or new_height != self.render_height:
            self._pending_width = new_width
            self._pending_height = new_height
            # Debounce: wait after last resize before sending to client
            self._resize_timer.start(self._resize_debounce_ms)

    def _query_point_at(self, x, y):
        """Query point index at render coordinates."""
        if self.send_command:
            self.send_command(self.client_id, {
                'cmd': 'QUERY_POINT',
                'x': x,
                'y': y
            })

    def _do_resize(self):
        """Actually send resize command after debounce delay."""
        if self._pending_width != self.render_width or self._pending_height != self.render_height:
            old_width, old_height = self.render_width, self.render_height
            self.render_width = self._pending_width
            self.render_height = self._pending_height


            # Send resize command to client
            if self.send_command:
                self.send_command(self.client_id, {
                    'cmd': 'RESIZE',
                    'width': self.render_width,
                    'height': self.render_height
                })
                self.request_render(immediate=True)


class MainWindow(QMainWindow):
    """Main window - ZMQ host with 2x2 viewport grid."""

    def __init__(self, port=DEFAULT_PORT, config=None):
        super().__init__()
        self.setWindowTitle(f"NDV Display (v{APP_VERSION})")
        self.setGeometry(50, 50, 1400, 900)
        self.setWindowIcon(QIcon(str(pl.Path(__file__).parent / "ico" / "MNDV.ico")))

        # Load config
        self.config = config or load_config()

        self.port = port
        self.num_clients = 0  # No clients initially - spawned on Generate
        self.initial_width = 100  # some dummy size, should be never used
        self.initial_height = 100

        # Render-head processes (mndv_cli.py, run locally in this Python env)
        self.head_processes = []

        # Data
        self.xyzsc_list = []
        self.current_idx = 0
        self.loaded_data = None  # Stores loaded Nd data for rebuild
        self.current_data_path = None  # Path to current data file (legacy)

        # Label filter state (Filter tab)
        self._label_filter: dict = {}       # label_name -> set of visible int values
        self._label_checkboxes: dict = {}   # label_name -> {value: QCheckBox}

        # Charge percentile filter state (Filter tab) — q in [0, 1]; full range = no filter
        self._charge_q_lo: float = 0.0
        self._charge_q_hi: float = 1.0
        self._charge_use_abs: bool = False  # filter on |q| vs signed q

        # Dataset structure (v3.7+)
        self.current_ds_dir = None  # Current dataset directory
        self.current_frames_id = None  # Current frames_id for loaded frames
        self.frames_info = {}  # frames_id -> {n_rot, n_steps, n_heads}

        # Animation timer
        self.animation_timer = QTimer()
        self.animation_timer.timeout.connect(self._advance_frame)

        # Frame index throttling using ThrottledSender
        self._frame_idx_sender = ThrottledSender(
            send_fn=self._do_send_frame_idx_value,
            throttle_ms=FRAME_INDEX_THROTTLE_MS
        )
        
        # Auto-FPS controller (initialized after viewports are created)
        self._auto_fps_controller: AutoFPSController = None  # type: ignore

        # Setup ZMQ host
        self.zmq_thread = ZMQHostThread(port, config=self.config)
        self.zmq_thread.client_registered.connect(self._on_client_registered)
        self.zmq_thread.image_received.connect(self._on_image_received)
        self.zmq_thread.response_received.connect(self._on_response_received)
        self.zmq_thread.port_bound.connect(self._on_port_bound)

        # Setup UI
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout()
        central.setLayout(main_layout)

        # Viewport grid (empty initially - populated on Generate)
        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout()
        self.grid_layout.setSpacing(2)
        self.grid_widget.setLayout(self.grid_layout)
        self.viewports = []

        # Stereo parallax: a 1-head dataset can be shown as 2 viewports.
        # head_source[client_idx] = data-head that client renders (stereo: both 0).
        # head_eye[client_idx]    = stereo eye (-1 left / +1 right / 0 normal).
        self.head_source = []
        self.head_eye = []
        self.stereo_mode = False
        # Maximize-on-double-click state (item 5 of UX polish)
        self._maximized_head = None        # client_id of currently maximized head, or None
        self._maximized_orig_pos = None    # (row, col, rspan, cspan) before maximize
        self._grid_dims = (0, 0)           # (rows, cols) of current viewport grid
        # Display clients spawned in _on_port_bound after ZMQ confirms port
        self.display_processes = []

        control_panel = self._create_control_panel()

        main_layout.addWidget(self.grid_widget, 3)
        main_layout.addWidget(control_panel, 1)

        # Status bar — shows hovered head (and other transient info)
        self._status_default = "Ready - click Generate to spawn clients"
        self.statusBar().showMessage(self._status_default)

        # Start ZMQ server only (no clients yet)
        self.zmq_thread.start()
        log.info(" Ready - click Generate to spawn clients")

    def _spawn_display_clients(self):
        """Spawn display client processes based on config.

        Resolution: try `{name}_display_client.py` first (legacy single-purpose
        clients like `image`), then `{name}.py` (e.g. the unified
        `display_client`).
        """
        clients = self.config.get('displays', {}).get('clients', [])
        script_dir = pl.Path(__file__).parent

        for client_name in clients:
            candidates = [
                script_dir / f"{client_name}_display_client.py",
                script_dir / f"{client_name}.py",
            ]
            script_path = next((p for p in candidates if p.exists()), None)
            if script_path is None:
                log.warning(f" Display client not found for {client_name!r} "
                            f"(tried: {[p.name for p in candidates]})")
                continue
            log.info(f" Spawning display client: {client_name} -> {script_path.name}")
            try:
                out = _child_output(f"display_{client_name}")
                proc = subprocess.Popen(
                    [sys.executable, str(script_path), '--port', str(self.port), '--name', client_name],
                    cwd=str(script_dir), stdout=out, stderr=subprocess.STDOUT,
                )
                out.close()
                proc.out_path = out.name
                self.display_processes.append((client_name, proc))
            except Exception as e:
                log.warning(f" Failed to spawn {client_name}: {e}")

    def _kill_display_clients(self):
        """Terminate all display client processes."""
        if not self.display_processes:
            return

        # Send quit message to all display clients via ZMQ
        self._broadcast_to_displays({'type': 'QUIT'})
        time.sleep(0.5)  # Give time to process quit

        # Terminate processes
        for name, proc in self.display_processes:
            try:
                proc.terminate()
                proc.wait(timeout=2)
                log.info(f" Display '{name}' terminated")
            except:
                try:
                    proc.kill()
                    log.info(f" Display '{name}' killed")
                except:
                    pass
        self.display_processes.clear()

    def _broadcast_to_renderers(self, cmd: dict):
        """Send command to all registered head renderer clients."""
        self.zmq_thread.send_to_all(cmd, type_filter='head_renderer')

    def _broadcast_to_displays(self, msg: dict):
        """Send message to all registered display clients."""
        self.zmq_thread.send_to_all(msg, type_filter='display')

    def _rebuild_clients(self, num_heads):
        """Rebuild clients and viewports for new head count."""
        if num_heads == self.num_clients:
            return  # No change needed

        log.info(f" Rebuilding: {self.num_clients} -> {num_heads} heads")

        # Kill excess clients if shrinking
        while len(self.head_processes) > num_heads:
            proc = self.head_processes.pop()
            killed_id = len(self.head_processes)
            log.info(f" Killing excess client {killed_id}")
            # Send QUIT command before terminating
            self.zmq_thread.send_command(killed_id, {'cmd': 'QUIT'})
            # Removed from ZMQ tracking when quit akn received

            time.sleep(0.6)  # Give time to process quit
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception as e:
                log.info(f" Error terminating client: {e}")

        # Drop maximize state — viewports being recreated
        self._maximized_head = None
        self._maximized_orig_pos = None
        self._grid_dims = (0, 0)

        # Clear viewport grid
        for vp in self.viewports:
            self.grid_layout.removeWidget(vp)
            vp.deleteLater()
        self.viewports.clear()

        # Clear grid stretches
        for i in range(self.grid_layout.rowCount()):
            self.grid_layout.setRowStretch(i, 0)
        for i in range(self.grid_layout.columnCount()):
            self.grid_layout.setColumnStretch(i, 0)

        # Calculate new grid dimensions (handle 0 heads case)
        if num_heads == 0:
            grid_cols = 0
            grid_rows = 0
            log.info(f" All clients destroyed")
        else:
            grid_cols = math.ceil(math.sqrt(num_heads))
            grid_rows = math.ceil(num_heads / grid_cols)
            log.info(f" Creating {grid_rows}x{grid_cols} viewport grid for {num_heads} heads")

        # Create new viewports
        for i in range(num_heads):
            vp = ViewportWidget(i, config=self.config)
            vp.send_command = self._send_command
            vp.on_scale_changed = self._on_viewport_scale_changed
            vp.hover_entered.connect(self._on_viewport_hover_entered)
            vp.hover_left.connect(self._on_viewport_hover_left)
            vp.double_clicked.connect(self._on_viewport_double_clicked)
            self.viewports.append(vp)
            row, col = i // grid_cols, i % grid_cols
            self.grid_layout.addWidget(vp, row, col)

        # Remember grid dimensions for maximize span
        self._grid_dims = (grid_rows, grid_cols)

        # Set equal stretch for all rows and columns
        for r in range(grid_rows):
            self.grid_layout.setRowStretch(r, 1)
        for c in range(grid_cols):
            self.grid_layout.setColumnStretch(c, 1)

        # Spawn additional clients if growing
        old_count = len(self.head_processes)
        self.num_clients = num_heads

        # wait to let viewports initialize
        time.sleep(0.3)

        # get render dimensions
        if num_heads > 0:
            # take first vp
            vp = self.viewports[0]
            self.initial_width = vp.render_width
            self.initial_height = vp.render_height

        for i in range(old_count, num_heads):
            # Render head: Open3D offscreen renderer in the host's own Python env (all platforms)
            cmd = [
                sys.executable, str(SCRIPT_DIR / "mndv_cli.py"),
                "--id", str(i), "--width", str(self.initial_width),
                "--height", str(self.initial_height),
                "--host", "127.0.0.1", "--port", str(self.port),
            ]
            popen_kw = dict(cwd=str(SCRIPT_DIR))
            if sys.platform == 'win32':
                popen_kw['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                popen_kw['start_new_session'] = True
            log.info(f" Starting client {i}: {' '.join(cmd)}")

            out = _child_output(f"client_{i}")  # stdout+stderr -> logs/client_{i}.out
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, **popen_kw)
            out.close()
            proc.out_path = out.name
            self.head_processes.append(proc)
            time.sleep(0.5)  # Stagger startups
            if proc.poll() is not None:
                log.error(f" Client {i} failed to start (exit {proc.returncode}). Output:\n{_read_child_output(proc)}")

        log.info(f" Now have {len(self.head_processes)} clients, {len(self.viewports)} viewports")
        
        # Initialize or update AutoFPSController
        if num_heads > 0:
            if self._auto_fps_controller is None:
                self._auto_fps_controller = AutoFPSController(
                    client_count=num_heads,
                    on_all_received=self._advance_frame,
                    on_display_images=self._display_auto_fps_images
                )
            else:
                self._auto_fps_controller.set_client_count(num_heads)
        else:
            if self._auto_fps_controller:
                self._auto_fps_controller.enabled = False

    def _send_command(self, client_id, cmd):
        """Send command to specific client."""
        self.zmq_thread.send_command(client_id, cmd)

    def _on_port_bound(self, port: int):
        """Update port when ZMQ binds and spawn display clients."""
        if port != self.port:
            log.info(f" Port {self.port} in use, bound to {port}")
            self.port = port
        self._spawn_display_clients()

    def _on_client_registered(self, client_id, width, height):
        """Handle client registration."""
        log.info(f" Client {client_id} ready ({width}x{height})")
        self.status_label.setText(f"Clients: {self.zmq_thread._client_count}/{self.num_clients + len(self.display_processes)}")

    def _on_image_received(self, client_id, img_bytes, shape, render_ms):
        """Handle received image."""
        if not isinstance(client_id, int):  # display clients don't send images
            return
        # Try auto-FPS controller first
        if self._auto_fps_controller and self._auto_fps_controller.enabled:
            self._auto_fps_controller.on_image_received(
                client_id, (img_bytes, shape, render_ms)
            )
        elif 0 <= client_id < len(self.viewports):
            # Normal mode: update immediately
            self.viewports[client_id].set_image(img_bytes, shape, render_ms)
            self.timing_label.setText(f"Client {client_id}: {render_ms:.1f}ms")
    
    def _display_auto_fps_images(self, images: dict):
        """Display buffered auto-fps images (callback for AutoFPSController)."""
        max_ms = 0.0
        for cid, (img, shp, ms) in images.items():
            if 0 <= cid < len(self.viewports):
                self.viewports[cid].set_image(img, shp, ms)
            max_ms = max(max_ms, ms)
        self.timing_label.setText(f"All: {max_ms:.1f}ms")

    def _on_response_received(self, client_id, response):
        """Handle response from client."""
        if 'quit' in response:
            log.info(f" Client {client_id} acknowledged QUIT")
            self.zmq_thread.remove_client(client_id)
            self.status_label.setText(f"Clients: {self.zmq_thread._client_count}/{self.num_clients + len(self.display_processes)}")
            return
        elif 'error' in response:
            log.info(f" Client {client_id} error: {response['error']}")
            return

        if not isinstance(client_id, int):  # display client acks, nothing to do
            return
        # Print notable responses
        if 'frame_count' in response:  # response to LOAD_FRAMES_FILE
            log.info(f" Client {client_id}: loaded {response['frame_count']} frames")
            # Setup and render after successful frame load
            if 0 <= client_id < len(self.viewports):
                vp = self.viewports[client_id]
                # Send resize to match viewport
                self.zmq_thread.send_command(client_id, {
                    'cmd': 'RESIZE',
                    'width': vp.render_width,
                    'height': vp.render_height
                })
                # Apply all current settings from GUI to this client
                self._sync_all_settings_to_client(client_id)
                vp.request_render()
        elif 'point_index' in response:
            idx = response['point_index']
            x, y = response.get('query_x', 0), response.get('query_y', 0)
            if idx >= 0:
                # Build label info string
                label_info = ""
                labels = {}
                if hasattr(self, 'loaded_data') and self.loaded_data:
                    labels = self.loaded_data.get('labels', {})
                    if labels:
                        label_parts = []
                        for label_name, label_vals in labels.items():
                            if idx < len(label_vals):
                                label_parts.append(f"{label_name}={label_vals[idx]}")
                        if label_parts:
                            label_info = " [" + ", ".join(label_parts) + "]"

                log.info(f" Client {client_id}: Point at ({x},{y}) = index {idx}{label_info}")
                self.point_label.setText(f"Point: {idx}{label_info} (client {client_id})")

                # Broadcast to display clients
                self._broadcast_to_displays({
                    'type': 'POINT_QUERY',
                    'point_id': idx,
                    'head': client_id,
                    'client_id': client_id,
                    'x': x,
                    'y': y
                })
            else:
                log.info(f" Client {client_id}: No point at ({x},{y})")
                self.point_label.setText(f"Point: -- (client {client_id})")

    def _sync_all_settings_to_client(self, client_id):
        """Send all current UI settings to a specific client."""
        # Point size (using SliderWidget's get_send_value)
        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_POINT_SIZE', 
            'size': self.point_size_widget.get_send_value()
        })

        # Background color
        r = self.red_slider.value() / 100.0
        g = self.green_slider.value() / 100.0
        b = self.blue_slider.value() / 100.0
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_BACKGROUND', 'r': r, 'g': g, 'b': b})

        # Projection mode
        is_perspective = self.perspective_checkbox.isChecked()
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_PROJECTION', 'perspective': is_perspective})

        # Vector field settings
        show_field = self.show_field_checkbox.isChecked()
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_SHOW_FIELD', 'show': show_field})

        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_FIELD_SCALE', 
            'size': self.field_scale_widget.get_send_value()
        })

        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_FIELD_COLOR', 
            'gray': self.field_color_widget.get_send_value()
        })

        # Line width (with perspective factor)
        line_width_factor = 1. if is_perspective else 10.
        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_FIELD_LINE_WIDTH', 
            'width': self.field_line_width_widget.get_send_value() * line_width_factor
        })

        # Rendering settings
        self.zmq_thread.send_command(client_id, self._build_rendering_cmd())

        # Point mask (per data-head; stereo views both use head 0)
        self.zmq_thread.send_command(
            client_id, self._build_point_mask_cmd(self._data_head(client_id)))

        # Point modifier mode
        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_POINT_MODIFIER',
            'mode': self.point_modifier_combo.currentText()
        })

        # Field modifier mode
        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_FIELD_MODIFIER',
            'mode': self.field_modifier_combo.currentText()
        })

        # Stereo parallax: this client's eye, and the shared scale.
        eye = self.head_eye[client_id] if client_id < len(self.head_eye) else 0
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_PARALLAX_EYE', 'eye': eye})
        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_PARALLAX',
            'scale': self.parallax_widget.get_send_value()
        })

    def _build_rendering_cmd(self):
        """Build SET_RENDERING command from current UI state."""
        msaa_text = self.msaa_combo.currentText()
        msaa = int(msaa_text.split()[0])
        return {
            'cmd': 'SET_RENDERING',
            'msaa': msaa,
            'antialiasing': self.aa_checkbox.isChecked(),
            # Post-processing (and everything that needs it: temporal AA, ambient occlusion) and shadows are off:
            # its tone mapping and dithering alter the data colours, and the points are unlit. The head still
            # accepts these fields.
            'aa_temporal': False,
            'ambient_occlusion': False,
            'ao_ssct': False,
            'post_processing': False,
            'shadowing': False,   # unlit points: shadows change nothing (measured)
            'shadow_type': 'PCF',
        }

    # =========================================================================
    # Label Filter (tab 4)
    # =========================================================================

    def _rebuild_filter_tab(self):
        """Rebuild Filter tab contents from current loaded_data labels."""
        # Clear existing widgets
        while self._filter_layout.count():
            item = self._filter_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._label_checkboxes = {}

        labels = (self.loaded_data or {}).get('labels', {})
        if not labels:
            self._filter_layout.addWidget(QLabel("No labels in this dataset."))
            self._filter_layout.addStretch()
            return

        for lname, label_arr in labels.items():
            arr = label_arr.tolist() if hasattr(label_arr, 'tolist') else label_arr
            unique_vals = sorted(set(arr))
            group = QGroupBox(lname)
            group_layout = QVBoxLayout()
            group.setLayout(group_layout)

            btn_row = QHBoxLayout()
            all_btn = QPushButton("All")
            none_btn = QPushButton("None")
            btn_row.addWidget(all_btn)
            btn_row.addWidget(none_btn)
            group_layout.addLayout(btn_row)

            checkboxes = {}
            for val in unique_vals:
                cb = QCheckBox(str(val))
                cb.setChecked(True)
                cb.stateChanged.connect(self._on_filter_changed)
                group_layout.addWidget(cb)
                checkboxes[val] = cb

            self._label_checkboxes[lname] = checkboxes
            all_btn.clicked.connect(lambda _checked, cbs=checkboxes: self._set_all_checkboxes(cbs, True))
            none_btn.clicked.connect(lambda _checked, cbs=checkboxes: self._set_all_checkboxes(cbs, False))
            self._filter_layout.addWidget(group)

        self._filter_layout.addStretch()

    def _on_show_all_clicked(self):
        """Reset all label filters and the charge percentile range — show every point."""
        for checkboxes in self._label_checkboxes.values():
            for cb in checkboxes.values():
                cb.blockSignals(True)
                cb.setChecked(True)
                cb.blockSignals(False)
        self._label_filter = {}
        # Reset percentile too (also re-sends mask + re-renders)
        self._reset_charge_percentile()

    def _set_all_checkboxes(self, checkboxes, checked):
        """Bulk check/uncheck a group of checkboxes then apply filter."""
        for cb in checkboxes.values():
            cb.blockSignals(True)
            cb.setChecked(checked)
            cb.blockSignals(False)
        self._on_filter_changed()

    def _on_filter_changed(self):
        """Handle any label checkbox change — recompute mask and broadcast."""
        new_filter = {}
        for lname, checkboxes in self._label_checkboxes.items():
            checked_vals = {val for val, cb in checkboxes.items() if cb.isChecked()}
            all_vals = set(checkboxes.keys())
            # Empty or full selection = no constraint (empty = reset, avoids blank screen)
            if checked_vals and checked_vals != all_vals:
                new_filter[lname] = checked_vals
        self._label_filter = new_filter
        self._send_point_mask()
        self._render_all()

    def _compute_label_visible_mask(self):
        """Compute global boolean visibility mask from label filter, or None if no constraint."""
        labels = (self.loaded_data or {}).get('labels') or {}
        if not labels or not self._label_filter:
            return None
        n = len(next(iter(labels.values())))
        visible = np.ones(n, dtype=bool)
        for lname, label_arr in labels.items():
            if lname in self._label_filter:
                visible &= np.isin(label_arr, list(self._label_filter[lname]))
        return visible

    def _compute_charge_visible_mask(self, head_idx):
        """Compute per-head boolean visibility mask from charge percentile, or None if no constraint."""
        # Full range = no filter
        if self._charge_q_lo <= 0.0 and self._charge_q_hi >= 1.0:
            return None
        if self.loaded_data is None:
            return None
        heads = self.loaded_data.get('heads', [])
        if not (0 <= head_idx < len(heads)):
            return None
        charges = heads[head_idx].get('charges', {})
        if not charges:
            return None
        # Use the first (and typically only) named charge per head
        charge_arr = np.asarray(next(iter(charges.values())))
        if charge_arr.size == 0:
            return None
        # In abs mode, percentiles are taken over |q| so the range selects magnitude tails
        ref = np.abs(charge_arr) if self._charge_use_abs else charge_arr
        lo = np.quantile(ref, self._charge_q_lo)
        hi = np.quantile(ref, self._charge_q_hi)
        return (ref >= lo) & (ref <= hi)

    def _data_head(self, client_idx):
        """Data-head index a display client renders.

        Normally client i renders data head i; in stereo mode both views render
        data head 0 (see ``head_source``).
        """
        if 0 <= client_idx < len(self.head_source):
            return self.head_source[client_idx]
        return client_idx

    def _compute_point_mask(self, head_idx):
        """Compute int32 index array of visible points for head_idx, or None if all visible."""
        label_visible = self._compute_label_visible_mask()
        charge_visible = self._compute_charge_visible_mask(head_idx)

        if label_visible is None and charge_visible is None:
            return None
        if label_visible is None:
            visible = charge_visible
        elif charge_visible is None:
            visible = label_visible
        else:
            if len(label_visible) != len(charge_visible):
                log.warning(f"Mask size mismatch for head {head_idx}: label={len(label_visible)}, charge={len(charge_visible)}")
                return None
            visible = label_visible & charge_visible

        return None if visible.all() else np.where(visible)[0].astype(np.int32)

    def _build_point_mask_cmd(self, head_idx):
        """Build SET_POINT_MASK command dict for a specific head."""
        mask = self._compute_point_mask(head_idx)
        payload = mask.tobytes().hex() if mask is not None else None
        return {'cmd': 'SET_POINT_MASK', 'indices': payload}

    def _send_point_mask(self):
        """Send per-head point masks to all render clients."""
        if self.loaded_data is None:
            self._broadcast_to_renderers({'cmd': 'SET_POINT_MASK', 'indices': None})
            return
        for client_idx in range(self.num_clients):
            self.zmq_thread.send_command(
                client_idx, self._build_point_mask_cmd(self._data_head(client_idx)))

    # --- charge percentile helpers ---

    def _charge_slider_to_quantile(self, s: int) -> float:
        """Map slider position s to quantile q on a smooth log-tail axis.

        s = CHARGE_SLIDER_MIN → q = 10**(-MAX/DIVISOR)   (extreme low tail, e.g. 1e-8)
        s = 0                 → q = 0.5                  (median)
        s = CHARGE_SLIDER_MAX → q = 1 - 10**(-MAX/DIVISOR) (extreme high tail)

        Linear in log10(q) on the low half and linear in log10(1-q) on the high
        half, so a small step near the tails resolves a tiny quantile change while
        steps near the median move smoothly through 0.5.
        """
        if s == 0:
            return 0.5
        half = float(CHARGE_SLIDER_MAX)  # symmetric range, |MIN| == MAX
        log_half = np.log10(0.5)
        log_tail = -CHARGE_SLIDER_MAX / CHARGE_SLIDER_DIVISOR
        frac = abs(s) / half
        log_val = log_half + frac * (log_tail - log_half)
        if s < 0:
            return float(10.0 ** log_val)
        return float(1.0 - 10.0 ** log_val)

    def _format_charge_pct(self, q: float) -> str:
        """Render quantile q as a percentile string with extra precision in tails."""
        if q <= 0:
            return "0%"
        if q >= 1:
            return "100%"
        if q < 1e-3:
            return f"{q * 100:.2e}%"
        if q > 1 - 1e-3:
            return f"100 - {(1 - q) * 100:.2e}%"
        return f"{q * 100:.4f}%"

    def _apply_charge_bounds(self, lo_s: int, hi_s: int):
        """Set both charge sliders to lo_s/hi_s and refresh quantile state + labels."""
        self._charge_lo_slider.blockSignals(True)
        self._charge_hi_slider.blockSignals(True)
        self._charge_lo_slider.setValue(lo_s)
        self._charge_hi_slider.setValue(hi_s)
        self._charge_lo_slider.blockSignals(False)
        self._charge_hi_slider.blockSignals(False)
        self._charge_q_lo = self._charge_slider_to_quantile(lo_s)
        self._charge_q_hi = self._charge_slider_to_quantile(hi_s)
        self._charge_lo_label.setText(self._format_charge_pct(self._charge_q_lo))
        self._charge_hi_label.setText(self._format_charge_pct(self._charge_q_hi))

    def _on_charge_lo_changed(self, val):
        # If lo passes hi, swap so the dragged value becomes the new upper bound.
        hi_val = self._charge_hi_slider.value()
        if val > hi_val:
            self._apply_charge_bounds(hi_val, val)
        else:
            self._apply_charge_bounds(val, hi_val)

    def _on_charge_hi_changed(self, val):
        # If hi drops below lo, swap so the dragged value becomes the new lower bound.
        lo_val = self._charge_lo_slider.value()
        if val < lo_val:
            self._apply_charge_bounds(val, lo_val)
        else:
            self._apply_charge_bounds(lo_val, val)

    def _on_charge_released(self):
        """Apply the percentile mask when the user finishes dragging."""
        self._send_point_mask()
        self._render_all()

    def _on_charge_abs_toggled(self, checked: bool):
        self._charge_use_abs = bool(checked)
        # Quantile bounds are interpreted against a different reference — re-apply mask
        self._send_point_mask()
        self._render_all()

    def _reset_charge_percentile(self):
        self._charge_lo_slider.blockSignals(True)
        self._charge_hi_slider.blockSignals(True)
        self._charge_lo_slider.setValue(CHARGE_SLIDER_MIN)
        self._charge_hi_slider.setValue(CHARGE_SLIDER_MAX)
        self._charge_lo_slider.blockSignals(False)
        self._charge_hi_slider.blockSignals(False)
        self._charge_q_lo = 0.0
        self._charge_q_hi = 1.0
        self._charge_lo_label.setText(self._format_charge_pct(0.0))
        self._charge_hi_label.setText(self._format_charge_pct(1.0))
        self._send_point_mask()
        self._render_all()

    def _create_control_panel(self):
        """Create control panel with tabs."""
        panel = QWidget()
        panel.setMaximumWidth(350)
        layout = QVBoxLayout()
        panel.setLayout(layout)

        title = QLabel(f"NDV Display (v{APP_VERSION})")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-weight: bold; font-size: 16px; padding: 10px;")
        layout.addWidget(title)

        # Status (always visible)
        status_group = QGroupBox("Status")
        status_layout = QVBoxLayout()
        status_group.setLayout(status_layout)

        self.status_label = QLabel(f"Clients: 0/{self.num_clients + len(self.display_processes)}")
        status_layout.addWidget(self.status_label)

        self.timing_label = QLabel("Render: -- ms")
        status_layout.addWidget(self.timing_label)

        self.point_label = QLabel("Point: --")
        status_layout.addWidget(self.point_label)

        layout.addWidget(status_group)

        # Tab widget
        tabs = QTabWidget()
        layout.addWidget(tabs)

        # === TAB 1: Data ===
        tab1 = QWidget()
        tab1_layout = QVBoxLayout()
        tab1.setLayout(tab1_layout)

        # Array Navigation
        array_group = QGroupBox("Array Navigation")
        array_layout = QVBoxLayout()
        array_group.setLayout(array_layout)

        array_layout.addWidget(QLabel("Array Index:"))
        self.array_slider = QSlider(Qt.Orientation.Horizontal)
        self.array_slider.setRange(0, 0)
        self.array_slider.valueChanged.connect(self._on_array_changed)
        array_layout.addWidget(self.array_slider)

        self.array_label = QLabel("Array: 0/0")
        array_layout.addWidget(self.array_label)

        tab1_layout.addWidget(array_group)

        # Point Cloud Controls
        pc_group = QGroupBox("Point Cloud")
        pc_layout = QVBoxLayout()
        pc_group.setLayout(pc_layout)

        # Color mode selector
        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Color:"))
        self.color_mode_combo = QComboBox()
        self.color_mode_combo.addItems(["point_id", "z_depth"])  # Default options, updated on load
        self.color_mode_combo.currentIndexChanged.connect(self._on_color_mode_changed)
        self.color_mode_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        color_row.addWidget(self.color_mode_combo, 1)
        pc_layout.addLayout(color_row)

        # Point modifier selector
        modifier_row = QHBoxLayout()
        modifier_row.addWidget(QLabel("Modifier:"))
        self.point_modifier_combo = QComboBox()
        self.point_modifier_combo.addItems(['none', 'sub_layer0', 'swap'])
        self.point_modifier_combo.currentIndexChanged.connect(self._on_point_modifier_changed)
        self.point_modifier_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        modifier_row.addWidget(self.point_modifier_combo, 1)
        pc_layout.addLayout(modifier_row)

        # Normalization selector
        norm_row = QHBoxLayout()
        norm_row.addWidget(QLabel("Norm:"))
        self.norm_mode_combo = QComboBox()
        self.norm_mode_combo.addItems(nd_data.get_available_norms())
        self.norm_mode_combo.setCurrentText('cube')
        self.norm_mode_combo.currentIndexChanged.connect(self._on_norm_mode_changed)
        self.norm_mode_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        norm_row.addWidget(self.norm_mode_combo, 1)
        pc_layout.addLayout(norm_row)

        self.point_size_widget = SliderWidget(POINT_SIZE_SLIDER)
        self.point_size_widget.value_changed.connect(self._on_point_size_changed)
        pc_layout.addWidget(self.point_size_widget)

        tab1_layout.addWidget(pc_group)

        # Fields
        field_group = QGroupBox("Vector Field")
        field_layout = QVBoxLayout()
        field_group.setLayout(field_layout)

        self.show_field_checkbox = QCheckBox("Show Field")
        self.show_field_checkbox.setChecked(False)
        self.show_field_checkbox.stateChanged.connect(self._on_show_field_changed)
        field_layout.addWidget(self.show_field_checkbox)

        # Field modifier selector — names match the keys in client's field_dict
        field_mod_row = QHBoxLayout()
        field_mod_row.addWidget(QLabel("Field:"))
        self.field_modifier_combo = QComboBox()
        self.field_modifier_combo.addItems(['force', 'force_max1', 'link_layers', 'link_sequence'])
        self.field_modifier_combo.currentIndexChanged.connect(self._on_field_modifier_changed)
        self.field_modifier_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        field_mod_row.addWidget(self.field_modifier_combo, 1)
        field_layout.addLayout(field_mod_row)

        self.field_scale_widget = SliderWidget(FIELD_SCALE_SLIDER)
        self.field_scale_widget.value_changed.connect(self._on_field_scale_changed)
        field_layout.addWidget(self.field_scale_widget)

        self.field_color_widget = SliderWidget(FIELD_COLOR_SLIDER)
        self.field_color_widget.value_changed.connect(self._on_field_color_changed)
        field_layout.addWidget(self.field_color_widget)

        self.field_line_width_widget = SliderWidget(FIELD_LINE_WIDTH_SLIDER)
        self.field_line_width_widget.value_changed.connect(self._on_field_line_width_changed)
        field_layout.addWidget(self.field_line_width_widget)

        # Stereo parallax — enabled only when a 1-head dataset is loaded as 2 views.
        self.parallax_widget = SliderWidget(PARALLAX_SLIDER)
        self.parallax_widget.value_changed.connect(self._on_parallax_changed)
        self.parallax_widget.setValue(0)   # 0 until a stereo load sets the -0.017 default
        self.parallax_widget.setEnabled(False)
        field_layout.addWidget(self.parallax_widget)

        tab1_layout.addWidget(field_group)

        # Animation Controls
        anim_group = QGroupBox("Animation")
        anim_layout = QVBoxLayout()
        anim_group.setLayout(anim_layout)

        self.auto_play_checkbox = QCheckBox("Auto Play")
        self.auto_play_checkbox.stateChanged.connect(self._on_auto_play_changed)
        anim_layout.addWidget(self.auto_play_checkbox)

        self.auto_fps_checkbox = QCheckBox("Auto FPS")
        self.auto_fps_checkbox.stateChanged.connect(self._on_auto_fps_changed)
        anim_layout.addWidget(self.auto_fps_checkbox)

        anim_layout.addWidget(QLabel("Speed (FPS):"))
        self.fps_slider = QSlider(Qt.Orientation.Horizontal)
        self.fps_slider.setRange(1, 30)
        self.fps_slider.setValue(5)
        self.fps_slider.valueChanged.connect(self._on_fps_changed)
        anim_layout.addWidget(self.fps_slider)

        self.fps_label = QLabel("5 FPS")
        anim_layout.addWidget(self.fps_label)

        tab1_layout.addWidget(anim_group)

        # Actions
        actions_group = QGroupBox("Actions")
        actions_layout = QHBoxLayout()
        actions_group.setLayout(actions_layout)

        render_btn = QPushButton("Render All")
        render_btn.clicked.connect(self._render_all)
        actions_layout.addWidget(render_btn)

        reset_btn = QPushButton("Reset View")
        reset_btn.clicked.connect(self._reset_view)
        actions_layout.addWidget(reset_btn)

        exit_btn = QPushButton("Exit")
        exit_btn.clicked.connect(self.close)
        actions_layout.addWidget(exit_btn)

        tab1_layout.addWidget(actions_group)
        tab1_layout.addStretch()

        # Scrollable when the controls don't fit (small window / many groups), like the Filter tab's label list
        tab1_scroll = QScrollArea()
        tab1_scroll.setWidgetResizable(True)
        tab1_scroll.setFrameShape(QFrame.Shape.NoFrame)
        tab1_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tab1_scroll.setWidget(tab1)
        tabs.addTab(tab1_scroll, "Display")

        # === TAB 2: View ===
        tab2 = QWidget()
        tab2_layout = QVBoxLayout()
        tab2.setLayout(tab2_layout)

        # Camera
        camera_group = QGroupBox("Camera")
        camera_layout = QVBoxLayout()
        camera_group.setLayout(camera_layout)

        self.perspective_checkbox = QCheckBox("Perspective (uncheck for Ortho)")
        self.perspective_checkbox.setChecked(False)
        self.perspective_checkbox.stateChanged.connect(self._on_perspective_changed)
        camera_layout.addWidget(self.perspective_checkbox)

        self.sync_scale_checkbox = QCheckBox("Synchronize scale")
        self.sync_scale_checkbox.setChecked(True)
        camera_layout.addWidget(self.sync_scale_checkbox)

        tab2_layout.addWidget(camera_group)

        # Rendering Settings
        render_group = QGroupBox("Rendering")
        render_layout = QVBoxLayout()
        render_group.setLayout(render_layout)

        # MSAA
        msaa_row = QHBoxLayout()
        msaa_row.addWidget(QLabel("MSAA:"))
        self.msaa_combo = QComboBox()
        self.msaa_combo.addItems(["1 (Off)", "2", "4", "8"])
        self.msaa_combo.setCurrentIndex(3)  # Default to x8
        self.msaa_combo.currentIndexChanged.connect(self._on_rendering_changed)
        msaa_row.addWidget(self.msaa_combo)
        render_layout.addLayout(msaa_row)

        # Antialiasing. Post-processing is always off (see _build_rendering_cmd). Measured (Open3D 0.20): with PP
        # off, MSAA edge coverage only takes effect with AA on (9 grey levels at x8) and colours stay exact.
        self.aa_checkbox = QCheckBox("Antialiasing")
        self.aa_checkbox.setChecked(True)
        self.aa_checkbox.stateChanged.connect(self._on_rendering_changed)
        render_layout.addWidget(self.aa_checkbox)

        tab2_layout.addWidget(render_group)

        # Background
        bg_group = QGroupBox("Background")
        bg_layout = QVBoxLayout()
        bg_group.setLayout(bg_layout)

        for color, initial in [("Red", DEFAULT_BACKGROUND[0]),
                               ("Green", DEFAULT_BACKGROUND[1]),
                               ("Blue", DEFAULT_BACKGROUND[2])]:
            bg_layout.addWidget(QLabel(f"{color}:"))
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(int(initial * 100))
            slider.valueChanged.connect(self._on_background_changed)
            bg_layout.addWidget(slider)
            setattr(self, f"{color.lower()}_slider", slider)

        tab2_layout.addWidget(bg_group)
        tab2_layout.addStretch()

        tabs.addTab(tab2, "View")

        # === TAB 3: Data ===
        tab3 = QWidget()
        tab3_layout = QVBoxLayout()
        tab3.setLayout(tab3_layout)

        # Loaded dataset (path + params), wrapped; filled by _set_dataset_info
        loaded_group = QGroupBox("Loaded dataset")
        loaded_layout = QVBoxLayout()
        loaded_group.setLayout(loaded_layout)
        self.dataset_info_label = QLabel()
        self.dataset_info_label.setWordWrap(True)
        self.dataset_info_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        loaded_layout.addWidget(self.dataset_info_label)
        tab3_layout.addWidget(loaded_group)
        self._set_dataset_info(None)

        # Data Parameters
        params_group = QGroupBox("Parameters")
        params_layout = QVBoxLayout()
        params_group.setLayout(params_layout)

        # Row 1: Heads, Points
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Heads:"))
        self.heads_input = QLineEdit(str(max(self.num_clients, 2)))
        self.heads_input.setValidator(QIntValidator(0, 999))
        self.heads_input.setFixedWidth(50)
        row1.addWidget(self.heads_input)
        row1.addWidget(QLabel("Points:"))
        self.points_input = QLineEdit(str(N_POINTS))
        self.points_input.setValidator(QIntValidator(1, 9999999))
        self.points_input.setFixedWidth(80)
        row1.addWidget(self.points_input)
        row1.addStretch()
        params_layout.addLayout(row1)

        # Row 2: Dims, Rots, Steps
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Dims:"))
        self.dims_input = QLineEdit("10")
        self.dims_input.setValidator(QIntValidator(3, 1000))
        self.dims_input.setFixedWidth(40)
        row2.addWidget(self.dims_input)
        row2.addWidget(QLabel("Rots:"))
        self.n_rot_input = QLineEdit("10")
        self.n_rot_input.setValidator(QIntValidator(1, 100))
        self.n_rot_input.setFixedWidth(30)
        row2.addWidget(self.n_rot_input)
        row2.addWidget(QLabel("Steps:"))
        self.n_steps_input = QLineEdit("180")
        self.n_steps_input.setValidator(QIntValidator(1, 360))
        self.n_steps_input.setFixedWidth(40)
        row2.addWidget(self.n_steps_input)
        row2.addStretch()
        params_layout.addLayout(row2)

        tab3_layout.addWidget(params_group)

        # Actions
        actions_group = QGroupBox("Actions")
        actions_layout = QVBoxLayout()
        actions_group.setLayout(actions_layout)

        # Test button
        test_btn = QPushButton("Test (Save + Load)")
        test_btn.clicked.connect(self._generate_test_data)
        actions_layout.addWidget(test_btn)

        # Generate Examples button — builds the canonical datatour example
        # datasets for the current Dims x Heads (layers / rotation field / charge).
        gen_examples_btn = QPushButton("Generate Examples")
        gen_examples_btn.clicked.connect(self._generate_examples)
        actions_layout.addWidget(gen_examples_btn)

        # Save/Load buttons
        io_layout = QHBoxLayout()
        save_btn = QPushButton("Save...")
        save_btn.clicked.connect(self._on_save_data)
        io_layout.addWidget(save_btn)
        load_btn = QPushButton("Load...")
        load_btn.clicked.connect(self._on_load_data)
        io_layout.addWidget(load_btn)
        actions_layout.addLayout(io_layout)

        tab3_layout.addWidget(actions_group)
        tab3_layout.addStretch()

        tabs.addTab(tab3, "Data")

        # === TAB 4: Filter ===
        tab4 = QWidget()
        tab4_layout = QVBoxLayout()
        tab4.setLayout(tab4_layout)

        # Charge percentile range filter (per head, log-tail axis)
        charge_group = QGroupBox("Charge percentile (per head)")
        charge_layout = QVBoxLayout()
        charge_group.setLayout(charge_layout)

        self._charge_abs_checkbox = QCheckBox("Range over |q| (magnitude)")
        self._charge_abs_checkbox.setChecked(False)
        self._charge_abs_checkbox.toggled.connect(self._on_charge_abs_toggled)
        charge_layout.addWidget(self._charge_abs_checkbox)

        from_row = QHBoxLayout()
        from_row.addWidget(QLabel("From:"))
        self._charge_lo_label = QLabel(self._format_charge_pct(0.0))
        from_row.addWidget(self._charge_lo_label, 1)
        charge_layout.addLayout(from_row)

        self._charge_lo_slider = QSlider(Qt.Orientation.Horizontal)
        self._charge_lo_slider.setRange(CHARGE_SLIDER_MIN, CHARGE_SLIDER_MAX)
        self._charge_lo_slider.setValue(CHARGE_SLIDER_MIN)
        self._charge_lo_slider.valueChanged.connect(self._on_charge_lo_changed)
        self._charge_lo_slider.sliderReleased.connect(self._on_charge_released)
        charge_layout.addWidget(self._charge_lo_slider)

        to_row = QHBoxLayout()
        to_row.addWidget(QLabel("To:"))
        self._charge_hi_label = QLabel(self._format_charge_pct(1.0))
        to_row.addWidget(self._charge_hi_label, 1)
        charge_layout.addLayout(to_row)

        self._charge_hi_slider = QSlider(Qt.Orientation.Horizontal)
        self._charge_hi_slider.setRange(CHARGE_SLIDER_MIN, CHARGE_SLIDER_MAX)
        self._charge_hi_slider.setValue(CHARGE_SLIDER_MAX)
        self._charge_hi_slider.valueChanged.connect(self._on_charge_hi_changed)
        self._charge_hi_slider.sliderReleased.connect(self._on_charge_released)
        charge_layout.addWidget(self._charge_hi_slider)

        charge_reset_btn = QPushButton("Reset")
        charge_reset_btn.clicked.connect(self._reset_charge_percentile)
        charge_layout.addWidget(charge_reset_btn)

        tab4_layout.addWidget(charge_group)

        show_all_btn = QPushButton("Show All")
        show_all_btn.clicked.connect(self._on_show_all_clicked)
        tab4_layout.addWidget(show_all_btn)

        self._filter_scroll = QScrollArea()
        self._filter_scroll.setWidgetResizable(True)
        self._filter_content = QWidget()
        self._filter_layout = QVBoxLayout()
        self._filter_layout.addWidget(QLabel("Load a dataset to filter by labels."))
        self._filter_layout.addStretch()
        self._filter_content.setLayout(self._filter_layout)
        self._filter_scroll.setWidget(self._filter_content)
        tab4_layout.addWidget(self._filter_scroll)

        tabs.addTab(tab4, "Filter")

        return panel

    def _unpack_colors(self, c):
        """Unpack color column."""
        if len(c) == 0:
            return np.zeros((0, 3), dtype=np.float32)

        if isinstance(c[0], (np.floating, float)):
            c = c.astype(np.int32)

        if np.issubdtype(c.dtype, np.integer):
            c_uint = c.astype(np.uint32)
            r = ((c_uint >> 16) & 255) / 255.0
            g = ((c_uint >> 8) & 255) / 255.0
            b = (c_uint & 255) / 255.0
            return np.stack([r, g, b], axis=1).astype(np.float32)
        return np.array(list(c), dtype=np.float32)

    def _request_frame_idx(self, idx):
        """Request frame index change (throttled)."""
        self._frame_idx_sender.request(idx)

    def _do_send_frame_idx_value(self, idx):
        """Callback for ThrottledSender - actually send frame index."""
        self._broadcast_to_renderers({'cmd': 'SET_FRAME_INDEX', 'index': idx})

    def _on_array_changed(self, value):
        """Handle array change - send just index to all clients."""
        if not self.xyzsc_list:
            return

        self.current_idx = value

        # Throttled frame index send
        self._request_frame_idx(value)

        self.array_label.setText(f"Array: {value}/{len(self.xyzsc_list)-1}")

        # Request renders
        self._render_all()

    def _on_point_size_changed(self, send_value):
        """Handle point size change. Receives send_value from SliderWidget."""
        self._broadcast_to_renderers({'cmd': 'SET_POINT_SIZE', 'size': send_value})
        self._render_all()

    def _on_background_changed(self):
        """Handle background change."""
        r = self.red_slider.value() / 100.0
        g = self.green_slider.value() / 100.0
        b = self.blue_slider.value() / 100.0
        self._broadcast_to_renderers({'cmd': 'SET_BACKGROUND', 'r': r, 'g': g, 'b': b})
        self._render_all()

    def _on_perspective_changed(self, state):
        """Handle perspective toggle."""
        is_perspective = (state == Qt.CheckState.Checked.value)
        self._broadcast_to_renderers({'cmd': 'SET_PROJECTION', 'perspective': is_perspective})
        self._render_all()

    def _on_viewport_scale_changed(self, source_id, distance):
        """Synchronize zoom across all viewports when sync scale is enabled."""
        if not self.sync_scale_checkbox.isChecked():
            return
        for vp in self.viewports:
            if vp.client_id != source_id:
                vp.camera_distance = distance
                vp._camera_dirty = True
                vp.request_render()

    def _on_viewport_hover_entered(self, client_id):
        """Show hovered head identity in the status bar."""
        n = len(self.viewports)
        self.statusBar().showMessage(f"Head {client_id} / {n - 1}  (head_renderer-{client_id:04d})")

    def _on_viewport_hover_left(self, client_id):
        """Restore default status bar message when hover leaves a viewport."""
        self.statusBar().showMessage(self._status_default)

    def _on_viewport_double_clicked(self, client_id):
        """Toggle maximize/restore for the head whose viewport was double-clicked."""
        if self._maximized_head == client_id:
            self._restore_maximized_viewport()
        else:
            if self._maximized_head is not None:
                # Different head was maximized — collapse first, then maximize the new one
                self._restore_maximized_viewport()
            self._maximize_viewport(client_id)

    def _maximize_viewport(self, client_id):
        if not (0 <= client_id < len(self.viewports)):
            return
        rows, cols = self._grid_dims
        if rows <= 0 or cols <= 0 or (rows == 1 and cols == 1):
            return  # nothing to maximize against
        vp = self.viewports[client_id]
        idx = self.grid_layout.indexOf(vp)
        if idx < 0:
            return
        row, col, rspan, cspan = self.grid_layout.getItemPosition(idx)
        self._maximized_orig_pos = (row, col, rspan, cspan)
        self._maximized_head = client_id

        # Hide siblings; re-add this widget spanning the full grid; raise z-order
        for other in self.viewports:
            if other is not vp:
                other.hide()
        self.grid_layout.removeWidget(vp)
        self.grid_layout.addWidget(vp, 0, 0, rows, cols)
        vp.raise_()
        vp.show()
        self.statusBar().showMessage(f"Head {client_id} maximized — double-click to restore")

    def _restore_maximized_viewport(self):
        if self._maximized_head is None or self._maximized_orig_pos is None:
            return
        client_id = self._maximized_head
        if 0 <= client_id < len(self.viewports):
            vp = self.viewports[client_id]
            row, col, rspan, cspan = self._maximized_orig_pos
            self.grid_layout.removeWidget(vp)
            self.grid_layout.addWidget(vp, row, col, rspan, cspan)
        for other in self.viewports:
            other.show()
        self._maximized_head = None
        self._maximized_orig_pos = None
        self.statusBar().showMessage(self._status_default)

    def _on_show_field_changed(self, state):
        """Handle show field checkbox."""
        show = (state == Qt.CheckState.Checked.value)
        self._broadcast_to_renderers({'cmd': 'SET_SHOW_FIELD', 'show': show})
        self._render_all()

    def _on_field_scale_changed(self, send_value):
        """Handle field size slider change. Receives send_value from SliderWidget."""
        self._broadcast_to_renderers({'cmd': 'SET_FIELD_SCALE', 'size': send_value})
        self._render_all()

    def _on_field_color_changed(self, send_value):
        """Handle field color slider change. Receives send_value from SliderWidget."""
        self._broadcast_to_renderers({'cmd': 'SET_FIELD_COLOR', 'gray': send_value})
        self._render_all()

    def _on_parallax_changed(self, send_value):
        """Handle stereo parallax slider change. Broadcast shared scale to renderers."""
        self._broadcast_to_renderers({'cmd': 'SET_PARALLAX', 'scale': send_value})
        self._render_all()

    def _on_field_line_width_changed(self, send_value):
        """Handle line width slider change. Receives send_value from SliderWidget."""
        # Apply perspective factor (lines appear thinner in orthographic mode)
        is_perspective = self.perspective_checkbox.isChecked()
        line_width_factor = 1. if is_perspective else 10.
        self._broadcast_to_renderers({'cmd': 'SET_FIELD_LINE_WIDTH', 'width': send_value * line_width_factor})
        self._render_all()

    def _on_rendering_changed(self, _=None):
        """Handle any rendering setting change."""
        # Send all rendering settings to clients
        self._broadcast_to_renderers(self._build_rendering_cmd())
        self._render_all()

    def _flush_auto_fps_images(self):
        """Display any buffered auto-fps images and clear state."""
        if self._auto_fps_controller:
            self._auto_fps_controller.flush()

    def _on_auto_play_changed(self, state):
        """Handle auto-play toggle."""
        if state == Qt.CheckState.Checked.value:
            if self.auto_fps_checkbox.isChecked():
                # Auto-FPS mode: enable controller and trigger first frame
                if self._auto_fps_controller:
                    self._auto_fps_controller.enabled = True
                self._advance_frame()
            else:
                # Fixed FPS mode: use timer
                fps = self.fps_slider.value()
                interval = int(1000 / fps)
                self.animation_timer.start(interval)
        else:
            self.animation_timer.stop()
            if self._auto_fps_controller:
                self._auto_fps_controller.enabled = False

    def _on_auto_fps_changed(self, state):
        """Handle auto-FPS toggle."""
        auto_fps = state == Qt.CheckState.Checked.value
        # Disable FPS slider when auto-fps is on
        self.fps_slider.setEnabled(not auto_fps)
        self.fps_label.setEnabled(not auto_fps)
        # Switch mode if auto-play is active
        if self.auto_play_checkbox.isChecked():
            if auto_fps:
                self.animation_timer.stop()
                if self._auto_fps_controller:
                    self._auto_fps_controller.enabled = True
                self._advance_frame()
            else:
                if self._auto_fps_controller:
                    self._auto_fps_controller.enabled = False
                fps = self.fps_slider.value()
                interval = int(1000 / fps)
                self.animation_timer.start(interval)

    def _on_fps_changed(self, value):
        """Handle FPS slider change."""
        self.fps_label.setText(f"{value} FPS")
        if self.auto_play_checkbox.isChecked() and not self.auto_fps_checkbox.isChecked():
            interval = int(1000 / value)
            self.animation_timer.setInterval(interval)

    def _advance_frame(self):
        """Advance to next frame (called by animation timer).

        Uses the same throttled render queue as mouse interactions to avoid jamming.
        """
        if not self.xyzsc_list:
            return

        next_idx = (self.current_idx + 1) % len(self.xyzsc_list)
        self.current_idx = next_idx

        # Update slider without triggering _on_array_changed callback
        self.array_slider.blockSignals(True)
        self.array_slider.setValue(next_idx)
        self.array_slider.blockSignals(False)

        self.array_label.setText(f"Array: {next_idx}/{len(self.xyzsc_list)-1}")

        # Throttled frame index send
        self._request_frame_idx(next_idx)

        # Use throttled rendering (same queue as mouse interactions)
        for vp in self.viewports:
            vp.request_render()

    def _reset_view(self):
        """Reset all viewports to default camera position."""
        default_distance = 6.0
        default_azimuth = 0.0
        default_elevation = 0.0
        default_center = [0.0, 0.0, 0.0]

        for vp in self.viewports:
            vp.camera_distance = default_distance
            vp.camera_azimuth = default_azimuth
            vp.camera_elevation = default_elevation
            vp.camera_center = default_center.copy()

        self._broadcast_to_renderers({
            'cmd': 'SET_CAMERA',
            'distance': default_distance,
            'azimuth': default_azimuth,
            'elevation': default_elevation,
            'center': default_center
        })
        self._render_all()

    def _generate_test_data(self):
        """Generate test data: create dataset with dialog, then load it."""
        # Get parameters from UI
        num_heads = int(self.heads_input.text() or "1")

        if num_heads == 0:
            self._rebuild_clients(0)
            self.xyzsc_list = []
            self.loaded_data = None
            self.current_ds_dir = None
            self.current_frames_id = None
            self._set_dataset_info(None)
            self.array_slider.setRange(0, 0)
            self.array_slider.setValue(0)
            log.info(f" All clients destroyed, no data generated")
            return

        # Create dataset with dialog
        ds_dir = self._on_save_data()
        if not ds_dir:
            return  # User cancelled

        # Load the saved dataset
        self._load_dataset(ds_dir)

    def _generate_examples(self):
        """Generate Examples: chooser dialog, then build the selected example datasets.

        Always 1 head. Geometric shapes at 3D, 4D, 5D + the dialog's extra dimension (not the Data
        tab's Dims); each has 4 scaled layers, a ~10deg rotation field and a distance charge, with
        frames pre-built. Points and frames (Rots x Steps) come from the Data tab. Neural-network
        embeddings (opt-in) run generate_datasets.py --dims <extra> in the background.
        """
        import example_datasets

        n_points = int(self.points_input.text() or "1000")
        n_rot = int(self.n_rot_input.text() or "10")
        n_steps = int(self.n_steps_input.text() or "180")

        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        dlg = ExamplesDialog(n_points, n_rot, n_steps, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        extra_dim = dlg.extra_dim()
        if dlg.nn_selected():
            self._start_nn_examples(extra_dim)
        keys = dlg.selected_examples()
        if not keys:
            return
        log.info(f" Generating example datasets {keys}: 3/4/5D + {extra_dim}D, 1 head "
                 f"(frames {n_rot}x{n_steps}) — this may take a while...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            created = example_datasets.generate_example_datasets(
                DATASETS_DIR, extra_dim,
                n_rot=n_rot, n_steps=n_steps, n_points=n_points,
                force=False, log_fn=lambda m: log.info(m), examples=keys,
            )
        finally:
            QApplication.restoreOverrideCursor()
        log.info(f" Done — {len(created)} example datasets created")
        self.statusBar().showMessage(f"Generated {len(created)} example datasets in datasets/ — use Data → Load...", 10000)

    def _start_nn_examples(self, n_dims):
        """Run generate_datasets.py --dims n_dims (PCA / UMAP / FCN / CNN embeddings from
        datasets_config.yml) in the background."""
        proc = getattr(self, '_nn_examples_proc', None)
        if proc is not None and proc.poll() is None:
            log.info(" Neural-network examples are already being generated")
            return
        self._nn_examples_proc = subprocess.Popen(
            [sys.executable, str(SCRIPT_DIR / 'generate_datasets.py'), '--dims', str(n_dims)], cwd=str(SCRIPT_DIR))
        log.info(f" Started neural-network example generation ({n_dims}D) in the background "
                 "(generate_datasets.py); progress in this terminal and logs/generate_datasets_*.log")

    def _on_save_data(self):
        """Create new dataset with Nd point cloud data.

        Returns:
            Dataset directory path if saved, None if cancelled
        """
        # Get parameters from UI
        num_heads = int(self.heads_input.text() or "1")
        n = int(self.points_input.text() or "1000")
        d = int(self.dims_input.text() or "10")

        if num_heads == 0:
            log.info(" Cannot save data with 0 heads")
            return None

        # Ensure datasets root exists
        DATASETS_DIR.mkdir(parents=True, exist_ok=True)

        # Get dataset name via directory dialog
        ds_dir = QFileDialog.getExistingDirectory(
            self, "Select or Create Dataset Directory",
            str(DATASETS_DIR),
            QFileDialog.Option.ShowDirsOnly
        )
        if not ds_dir:
            return None  # User cancelled

        ds_dir = pl.Path(ds_dir)

        # Generate and save Nd data
        data = nd_data.generate_nd_data(num_heads, n, d, base_seed=42)
        nd_data.save_dataset_nd(ds_dir, data)

        log.info(f" Saved Nd data to {ds_dir}: {num_heads} heads, {n} samples, {d} dims")
        return ds_dir

    def _on_load_data(self):
        """Load dataset from directory dialog."""
        # Ensure datasets root exists
        DATASETS_DIR.mkdir(parents=True, exist_ok=True)

        # Select dataset directory
        ds_dir = QFileDialog.getExistingDirectory(
            self, "Select Dataset Directory",
            str(DATASETS_DIR),
            QFileDialog.Option.ShowDirsOnly
        )
        if ds_dir:
            self._load_dataset(pl.Path(ds_dir))

    def _load_dataset(self, ds_dir):
        """Load dataset from directory.

        Args:
            ds_dir: Path to dataset directory containing nd.pkl, OR a batch
                container holding `bNNN/` sub-datasets (a chooser is shown).
        """
        ds_dir = pl.Path(ds_dir)

        # Batch container detection — if no nd.pkl but bNNN/ children exist,
        # let the user pick which batch to open, then recurse with the child.
        if nd_data.is_batch_container(ds_dir):
            batches = nd_data.list_batches(ds_dir)
            log.info(f" Detected batch container {ds_dir.name} with {len(batches)} sub-datasets")
            dlg = BatchChoiceDialog(ds_dir, batches, self)
            if dlg.exec() != QDialog.DialogCode.Accepted or dlg.selected_path is None:
                return
            self._load_dataset(dlg.selected_path)
            return

        # Load and validate Nd data
        try:
            data = nd_data.load_dataset_nd(ds_dir)
        except FileNotFoundError:
            log.error(f" No nd.pkl found in {ds_dir}")
            return
        except ValueError as e:
            log.error(f" Error loading dataset: {e}")
            return

        num_heads = data['n_heads']
        n_samples = data['n_samples']
        n_dims = data['n_dims']

        log.info(f" Loading dataset {ds_dir.name}: {num_heads} heads, {n_samples} samples, {n_dims} dims")

        # Store dataset info
        self.loaded_data = data
        self.current_ds_dir = ds_dir
        self.frames_info = nd_data.load_frames_info(ds_dir)

        # Reset label filter and rebuild Filter tab
        self._label_filter = {}
        self._rebuild_filter_tab()
        # Reset charge percentile too — distributions differ per dataset
        if hasattr(self, '_charge_lo_slider'):
            self._charge_abs_checkbox.blockSignals(True)
            self._charge_abs_checkbox.setChecked(False)
            self._charge_abs_checkbox.blockSignals(False)
            self._charge_use_abs = False
            self._reset_charge_percentile()
        else:
            self._send_point_mask()  # Send null mask to clear any previous mask on clients

        # Load frames_info and show selection dialog (even if no frames yet)
        dialog = DatasetDialog(ds_dir, self.frames_info, n_heads=num_heads, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            log.info(" Frame configuration dialog cancelled - nothing loaded")
            return

        result = dialog.get_result()
        if result is None:
            return

        frames_id, n_rot, n_steps, generate_new, stereo = result
        self.current_frames_id = frames_id

        # Stereo: a 1-head dataset shown as 2 viewports (eyes -1/+1), both bound
        # to data-head 0. Otherwise one client per data head, no parallax.
        self.stereo_mode = bool(stereo) and num_heads == 1
        if self.stereo_mode:
            self.head_source = [0, 0]
            self.head_eye = [-1, +1]
        else:
            self.head_source = list(range(num_heads))
            self.head_eye = [0] * num_heads
        display_heads = len(self.head_source)
        # Parallax only applies to stereo views: default -0.017 there, 0 (and disabled) otherwise.
        self.parallax_widget.setValue(PARALLAX_SLIDER.slider_default if self.stereo_mode else 0)
        self.parallax_widget.setEnabled(self.stereo_mode)

        # Update UI with selected params
        self.n_rot_input.setText(str(n_rot))
        self.n_steps_input.setText(str(n_steps))

        # Broadcast samples info to display clients. Display owns the kind
        # decision: it loads the file and reads `sample_display_kind` from
        # the namespaced schema itself. Host just points at the file. We
        # prefer samples.npz when present and fall back to legacy samples.pkl.
        samples_npz = ds_dir / 'samples.npz'
        samples_pkl = ds_dir / 'samples.pkl'
        if samples_npz.exists() or samples_pkl.exists():
            labels = {}
            for k, v in data.get('labels', {}).items():
                if hasattr(v, 'tolist'):
                    labels[k] = v.tolist()
                else:
                    labels[k] = v

            samples_file = 'samples.npz' if samples_npz.exists() else 'samples.pkl'
            self._broadcast_to_displays({
                'type': 'LOAD_SAMPLES',
                'samples_file': samples_file,
                'data_dir': str(ds_dir),
                'labels': labels,
            })
            log.info(f" Broadcast samples file to displays (file={samples_file})")

        # Update UI inputs
        self.heads_input.setText(str(num_heads))
        self.points_input.setText(str(n_samples))
        self.dims_input.setText(str(n_dims))

        # Update color mode dropdown with available modes
        available_colors = nd_data.get_available_color_modes(data)
        current_color = self.color_mode_combo.currentText()
        self.color_mode_combo.blockSignals(True)
        self.color_mode_combo.clear()
        self.color_mode_combo.addItems(available_colors)
        if current_color in available_colors:
            self.color_mode_combo.setCurrentText(current_color)
        self.color_mode_combo.blockSignals(False)

        # Rebuild clients/viewports if count changed (stereo = 2 views for 1 head)
        self._rebuild_clients(display_heads)

        # Build frames if needed, or set up UI for existing frames
        if generate_new:
            self._build_frames()
        else:
            # Set up UI for existing frames
            num_frames = n_rot * n_steps
            self.xyzsc_list = list(range(num_frames))
            self.array_slider.setRange(0, num_frames - 1)
            self.array_slider.setValue(0)

        self._set_dataset_info(ds_dir, num_heads, n_samples, n_dims, self.current_frames_id,
                               n_rot, n_steps, self.stereo_mode)

        # Wait for clients to connect (renderers = display heads, stereo => 2)
        expected_clients = display_heads + len(self.display_processes)
        if self.zmq_thread._client_count < expected_clients:
            log.info(f" Waiting for {expected_clients} clients to connect ({display_heads} renderers + {len(self.display_processes)} displays)...")
            for i in range(6000):  # Wait up to 10 minutes
                QApplication.processEvents()
                time.sleep(0.1)
                if self.zmq_thread._client_count >= expected_clients:
                    break
                if self.zmq_thread.cleaning_up:
                    break
                if i % 100 == 99:
                    log.info(f" Still waiting... {self.zmq_thread._client_count}/{expected_clients} clients connected")
            log.info(f" {self.zmq_thread._client_count} clients connected")

        # Load frames into renderers
        self._load_norm_frames()

    def _set_dataset_info(self, ds_dir, n_heads=0, n_points=0, n_dims=0, frames_id=None,
                          n_rot=0, n_steps=0, stereo=False):
        """Show which dataset is loaded, with its params, on the Data tab (None = nothing loaded)."""
        if ds_dir is None:
            self.dataset_info_label.setText("No dataset loaded")
            return
        ds_dir = pl.Path(ds_dir)
        try:
            name = ds_dir.resolve().relative_to(DATASETS_DIR.resolve()).as_posix()
        except ValueError:
            name = ds_dir.as_posix()
        views = " (stereo, 2 views)" if stereo else ""
        frames = (f"frames_{frames_id:05d}: {n_rot} rot × {n_steps} steps = {n_rot * n_steps} frames"
                  if frames_id is not None else "no frames")
        self.dataset_info_label.setText(
            f"<b>{html.escape(name)}</b><br>{n_heads} head{'' if n_heads == 1 else 's'}{views} · {n_points:,} points · {n_dims} dims<br>{frames}")
        self.dataset_info_label.setToolTip(str(ds_dir))

    def _build_frames(self):
        """Build frame projections for current dataset and frames_id.

        Generates one projection file per (head, norm_mode) combination
        in the frames_{frames_id}/ subdirectory.
        """
        if self.loaded_data is None or self.current_ds_dir is None:
            log.info(" No dataset loaded, cannot build frames")
            return

        n_rot = int(self.n_rot_input.text() or "10")
        n_steps = int(self.n_steps_input.text() or "180")

        if self.current_frames_id is None:
            self.current_frames_id = nd_data.get_next_frames_id(self.frames_info)

        nd_data.build_frames(
            self.current_ds_dir, self.loaded_data,
            n_rot, n_steps, self.current_frames_id,
            log_fn=log.info,
        )

        # Sync in-memory frames_info from disk (build_frames updated it)
        self.frames_info = nd_data.load_frames_info(self.current_ds_dir)

        # Update UI
        num_frames = n_rot * n_steps
        self.xyzsc_list = list(range(num_frames))
        self.array_slider.setRange(0, num_frames - 1)
        self.array_slider.setValue(0)

    def _load_norm_frames(self):
        """Tell clients to load frames for the currently selected norm mode."""
        if self.loaded_data is None or self.current_ds_dir is None:
            return

        if self.current_frames_id is None:
            log.warning(" No frames_id set, cannot load frames")
            return

        norm_mode = self.norm_mode_combo.currentText()
        frames_id = self.current_frames_id

        log.info(f" Loading frames #{frames_id} norm={norm_mode} for {self.num_clients} views")

        # Get relative path from script directory to frame files. Each display
        # client loads its data-head's frames (stereo: both clients -> head 0).
        script_dir = pl.Path(__file__).parent
        for client_idx in range(self.num_clients):
            frame_path = nd_data.get_frame_filepath(
                self.current_ds_dir, frames_id, self._data_head(client_idx), norm_mode
            )
            # Convert to path relative to script directory
            try:
                relative_path = frame_path.relative_to(script_dir)
            except ValueError:
                # Path is not under script_dir, use absolute
                relative_path = frame_path

            self.zmq_thread.send_command(client_idx, {
                'cmd': 'LOAD_FRAMES_FILE',
                'path': str(relative_path)
            })

        # Render is triggered in _on_response_received once each client
        # confirms frame_count — that path also syncs all UI settings first.

    def _on_color_mode_changed(self):
        """Handle color mode change - rebuild all projections."""
        color_mode = self.color_mode_combo.currentText()
        self._broadcast_to_renderers({'cmd': 'SET_COLOR_MODE', 'color_mode': color_mode})
        self._render_all()

    def _on_point_modifier_changed(self):
        """Handle point modifier mode change."""
        mode = self.point_modifier_combo.currentText()
        self._broadcast_to_renderers({'cmd': 'SET_POINT_MODIFIER', 'mode': mode})
        self._render_all()

    def _on_field_modifier_changed(self):
        """Handle field modifier mode change."""
        mode = self.field_modifier_combo.currentText()
        self._broadcast_to_renderers({'cmd': 'SET_FIELD_MODIFIER', 'mode': mode})
        self._render_all()

    def _on_norm_mode_changed(self):
        """Handle normalization mode change - just load different files."""
        if self.loaded_data is not None:
            self._load_norm_frames()

    def _render_all(self):
        """Request render from all clients."""
        for vp in self.viewports:
            vp.request_render()

    def closeEvent(self, event):
        """Handle close - shutdown clients."""
        log.info(" Closing - shutting down clients...")

        for i, proc in enumerate(self.head_processes):
            if proc.poll() is not None:
                log.info(f" Client {i} had exited (code {proc.returncode}). Output:\n{_read_child_output(proc)}")

        # Stop ZMQ (sends QUIT to clients)
        self.zmq_thread.stop()
        self.zmq_thread.wait(3000)  # Wait up to 3s

        # Terminate render-head processes
        for proc in self.head_processes:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except:
                proc.kill()

        # Terminate display processes
        self._kill_display_clients()

        log.info(" All clients terminated")
        event.accept()


def main():
    global log
    try:
        log = setup_logger()
        # Uncaught exceptions (incl. in Qt slots) go to host.log instead of only the terminal
        sys.excepthook = lambda *ei: log.critical("Uncaught exception", exc_info=ei)

        parser = argparse.ArgumentParser(description='NDV Display Host')
        parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='ZMQ port')
        args = parser.parse_args()

        log.info("=" * 60)
        log.info(f"NDV Display Host v{APP_VERSION}")
        log.info("=" * 60)
        log.info(f"Port: {args.port}")

        app = QApplication(sys.argv)
        window = MainWindow(
            port=args.port
        )
        window.show()

        log.info("Window shown")
        log.info("- Generate Test Data: Create point cloud")
        log.info("- Mouse drag/wheel in viewports: Camera control")
        log.info("- Close window: Terminates all clients")

    except Exception as e:
        tb = traceback.format_exc()
        log.error(f" Traceback: \n {tb}\n")
        
    finally:
        sys.exit(app.exec())


if __name__ == "__main__":
    main()

