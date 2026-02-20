"""
NDV Display is built as a Qt ZMQ Host for Open3D based Render Clients.

Acts as ZMQ ROUTER server on port 5555.
Spawns WSL client processes and manages dynamic viewport grid.
"""

import sys
import time
import subprocess
import re
import math
import json
import argparse
import logging

import numpy as np
import zmq
import pathlib as pl
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QGridLayout, QLabel, QPushButton,
                             QSlider, QGroupBox, QCheckBox, QComboBox, QTabWidget,
                             QLineEdit, QFileDialog, QSizePolicy, QDialog,
                             QListWidget, QListWidgetItem, QDialogButtonBox,
                             QSpinBox, QFormLayout, QFrame)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage, QIntValidator, QIcon

import queue as _queue
import yaml
import mndv_data as nd_data
import traceback

from mndv_utils import ThrottledSender, AutoFPSController
from mndv_widgets import SliderWidget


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


def get_wsl_host_ip():
    """Parse ipconfig to find WSL adapter IPv4 address."""
    result = subprocess.run(['ipconfig'], capture_output=True, text=True)

    lines = result.stdout.split('\n')
    in_wsl_section = False

    for line in lines:
        # Look for WSL adapter section
        if 'WSL' in line and 'adapter' in line.lower():
            in_wsl_section = True
            continue

        # Look for IPv4 in WSL section
        if in_wsl_section and 'IPv4 Address' in line:
            # Extract IP: "   IPv4 Address. . . . . . . . . . . : 172.19.208.1"
            match = re.search(r':\s*(\d+\.\d+\.\d+\.\d+)', line)
            if match:
                return match.group(1)

    raise RuntimeError("Could not find WSL adapter IP in ipconfig output")


# Import centralized constants
from mndv_constants import (
    DEFAULT_PORT, DEFAULT_BACKGROUND,
    POINT_SIZE_SLIDER, FIELD_SCALE_SLIDER, FIELD_COLOR_SLIDER, FIELD_LINE_WIDTH_SLIDER,
    FRAME_INDEX_THROTTLE_MS, DEFAULT_N_POINTS,
)

N_POINTS = DEFAULT_N_POINTS

SCRIPT_PATH = pl.Path(__file__).parent.resolve()
SCRIPT_PATH = "".join([v if i>0 else v.lower() for i,v in enumerate(str(SCRIPT_PATH).replace("\\", "/").split(":"))])
WSL_SCRIPT_PATH = "/mnt/" + SCRIPT_PATH  # "/mnt/d/development/Transformer_MSU_scripts"

# Datasets directory (relative to script)
DATASETS_DIR = pl.Path(__file__).parent / 'datasets'


class DatasetDialog(QDialog):
    """Modal dialog for dataset frame selection/generation."""

    def __init__(self, ds_dir, frames_info, parent=None):
        """Initialize dialog.

        Args:
            ds_dir: Path to dataset directory
            frames_info: Dict of frames_id -> {n_rot, n_steps, n_heads}
            parent: Parent widget
        """
        super().__init__(parent)
        self.ds_dir = ds_dir
        self.frames_info = frames_info
        self.selected_frames_id = None
        self.selected_n_rot = None
        self.selected_n_steps = None
        self.generate_new = False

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

        self.accept()

    def get_result(self):
        """Get dialog result.

        Returns:
            Tuple of (frames_id, n_rot, n_steps, generate_new)
            or None if cancelled
        """
        if self.result() == QDialog.DialogCode.Accepted:
            return (self.selected_frames_id, self.selected_n_rot,
                    self.selected_n_steps, self.generate_new)
        return None


class ZMQHostThread(QThread):
    """Thread for ZMQ ROUTER server."""

    client_registered = pyqtSignal(str, int, int)  # client_id, width, height
    image_received = pyqtSignal(int, bytes, tuple, float)  # client_id, data, shape, render_ms
    response_received = pyqtSignal(int, dict)  # client_id, response
    port_bound = pyqtSignal(int)  # Emits actual port after successful bind

    def __init__(self, port=DEFAULT_PORT, config=None):
        super().__init__()
        self.port = port
        self.ip = '127.0.0.1'
        self.config = config or {}

        # Config values with defaults
        zmq_config = self.config.get('zmq', {})
        self.poll_timeout_ms = zmq_config.get('poll_timeout_ms', 100)
        self.port_retry_count = zmq_config.get('port_retry_count', 1000)

        try:
            self.ip = get_wsl_host_ip()
        except RuntimeError:
            pass

        self.running = False
        self.cleaning_up = False
        self.context = None
        self.socket = None
        self.clients = {}  # identity -> client_id  (only touched inside run())
        self.pending_commands = {}  # client_id -> list of commands  (only touched inside run())

        # Thread-safe outgoing queue: main thread enqueues, run() drains and sends
        self._outgoing: _queue.Queue = _queue.Queue()
        # Read-only snapshot for main thread (int assignment is GIL-atomic)
        self._client_count = 0

        # Queue monitoring
        self.in_flight = {}  # client_id -> count of sent commands awaiting response
        self.total_sent = 0
        self.total_received = 0
        self._last_log_time = 0

    def run(self):
        """Run ZMQ server loop."""
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.ROUTER)

        self.socket.setsockopt(zmq.SNDHWM, 0)  # No send high-water mark
        self.socket.setsockopt(zmq.RCVHWM, 0)  # No recv high-water mark

        # Try binding, incrementing port if in use
        # Bind to all interfaces so both WSL clients and local display clients can connect
        for attempt in range(self.port_retry_count):
            try:
                # self.socket.bind(f"tcp://0.0.0.0:{self.port}")
                self.socket.bind(f"tcp://*:{self.port}")
                break
            except zmq.ZMQError as e:
                if e.errno == zmq.EADDRINUSE and attempt < self.port_retry_count - 1:
                    self.port += 1
                else:
                    raise

        self.port_bound.emit(self.port)
        log.info(f" ZMQ ROUTER listening on port {self.port}")

        self.running = True
        while self.running:
            self._drain_outgoing()
            try:
                if self.socket.poll(self.poll_timeout_ms):
                    # ROUTER receives: [identity, empty, message]
                    frames = self.socket.recv_multipart()
                    if len(frames) >= 2:
                        identity = frames[0]
                        message = frames[-1]

                        try:
                            data = message.decode('utf-8')
                            msg = json.loads(data)
                            self._handle_message(identity, msg)
                        except Exception as e:
                            msg_no_im = {k:(v if k != 'image_bytes' else '---') for k, v in msg.items() }
                            log.error(f" Parse error: {e}, identity: {identity}, message: {msg_no_im}")
                            tb = traceback.format_exc()
                            log.error(f" Traceback: \n {tb}\n")

            except Exception as e:
                if self.running:
                    log.info(f" Error: {e}")

        self._cleanup()

    def _handle_message(self, identity, msg):
        """Handle message from client."""
        client_id = msg.get('client_id', -1)
        msg_type = msg.get('type', '')
        if 'image_bytes' not in msg:
            log.debug(f"Received message from client={identity}, msg={msg}")

        # Handle display client registration (string IDs like "display:image")
        if msg_type == 'REGISTER_DISP':
            self.clients[identity] = client_id
            self.in_flight[client_id] = 0  # Initialize in-flight counter for display clients
            self._client_count = len(self.clients)
            log.info(f" Display client '{client_id}' registered")
            self.client_registered.emit(client_id, 0, 0)

            # Send any pending commands (e.g., load_samples sent before client connected)
            if client_id in self.pending_commands:
                for cmd in self.pending_commands[client_id]:
                    self._send_to_client(identity, cmd)
                del self.pending_commands[client_id]
        elif msg_type == 'REGISTER':
            self.clients[identity] = client_id
            self.in_flight[client_id] = 0  # Initialize in-flight counter
            self._client_count = len(self.clients)
            width = msg.get('width', 800)
            height = msg.get('height', 600)
            log.info(f" Client {client_id} registered (identity={identity})")
            self.client_registered.emit(str(client_id), width, height)

            # Send any pending commands
            if client_id in self.pending_commands:
                for cmd in self.pending_commands[client_id]:
                    self._send_to_client(identity, cmd)
                del self.pending_commands[client_id]

        elif 'ok' in msg:
            # Response from client - decrement in-flight counter
            self.total_received += 1
            if client_id in self.in_flight and self.in_flight[client_id] > 0:
                self.in_flight[client_id] -= 1

            # Log queue stats periodically (every 1 second)
            now = time.perf_counter()
            if now - self._last_log_time >= 1.0:
                self._log_queue_stats()
                self._last_log_time = now

            if 'image_bytes' in msg:
                # Image data
                img_bytes = bytes.fromhex(msg['image_bytes'])
                shape = tuple(msg['shape'])
                render_ms = msg.get('render_ms', 0)
                self.image_received.emit(client_id, img_bytes, shape, render_ms)
            else:
                self.response_received.emit(client_id, msg)

    def _send_to_client(self, identity, cmd):
        """Send command to specific client."""
        self.socket.send_multipart([identity, json.dumps(cmd).encode()])

        # Track in-flight commands (only for numeric render clients)
        self.total_sent += 1
        client_id = self.clients.get(identity, -1)
        if isinstance(client_id, int) and client_id >= 0:
            self.in_flight[client_id] = self.in_flight.get(client_id, 0) + 1

    def _log_queue_stats(self):
        """Log queue statistics."""
        total_in_flight = sum(self.in_flight.values())
        in_flight_int = {cid: cnt for cid, cnt in self.in_flight.items() if isinstance(cid, int)}
        in_flight_rest = {cid: cnt for cid, cnt in self.in_flight.items() if not isinstance(cid, int)}
        in_flight_merged = sorted(in_flight_int.items())+list(in_flight_rest.items())
        per_client = ", ".join(f"c{cid}:{cnt}" for cid, cnt in in_flight_merged)

        log.debug(f" sent={self.total_sent} recv={self.total_received} in_flight={total_in_flight} ({per_client})")

    # ------------------------------------------------------------------
    # Public interface — safe to call from any thread; only enqueues.
    # All actual socket work happens inside run() via _drain_outgoing().
    # ------------------------------------------------------------------

    def send_command(self, client_id, cmd):
        """Queue a command for a specific client (thread-safe)."""
        self._outgoing.put(('send', client_id, cmd))

    def send_to_all(self, cmd, type_filter=None):
        """Queue a broadcast command (thread-safe).

        type_filter: only send to clients whose identity contains this string.
        """
        self._outgoing.put(('broadcast', type_filter, cmd))

    def remove_client(self, client_id):
        """Queue removal of a client from tracking (thread-safe)."""
        self._outgoing.put(('remove', client_id))

    def stop(self):
        """Queue server stop — sends QUIT to render clients then shuts down (thread-safe)."""
        self._outgoing.put(('stop',))

    # ------------------------------------------------------------------
    # Internal — only called from inside run()
    # ------------------------------------------------------------------

    def _drain_outgoing(self):
        """Process all pending outgoing items from the queue (runs in ZMQ thread)."""
        try:
            while True:
                item = self._outgoing.get_nowait()
                action = item[0]

                if action == 'send':
                    client_id, cmd = item[1], item[2]
                    identity = next(
                        (i for i, cid in self.clients.items() if cid == client_id), None
                    )
                    if identity:
                        self._send_to_client(identity, cmd)
                    else:
                        self.pending_commands.setdefault(client_id, []).append(cmd)

                elif action == 'broadcast':
                    type_filter, cmd = item[1], item[2]
                    for identity in list(self.clients):
                        if type_filter is None or type_filter in identity.decode():
                            self._send_to_client(identity, cmd)

                elif action == 'remove':
                    client_id = item[1]
                    identity_to_remove = next(
                        (i for i, cid in self.clients.items() if cid == client_id), None
                    )
                    if identity_to_remove:
                        del self.clients[identity_to_remove]
                        log.info(f" Removed client {client_id} from ZMQ tracking")
                    self.pending_commands.pop(client_id, None)
                    self.in_flight.pop(client_id, None)
                    self._client_count = len(self.clients)
                    if self.cleaning_up and len(self.clients) == 0:
                        self.running = False

                elif action == 'stop':
                    # Send QUIT to render clients only; display clients quit via _kill_display_clients
                    for identity in list(self.clients):
                        if 'head_renderer' in identity.decode():
                            self._send_to_client(identity, {'cmd': 'QUIT'})
                    self.cleaning_up = True
                    if len(self.clients) == 0:
                        self.running = False

        except _queue.Empty:
            pass
        except Exception as e:
            log.error(f" Error processing outgoing queue item: {e}")
            log.error(f" Traceback:\n{traceback.format_exc()}")
            # Thread continues — next iteration will drain remaining items

    def _cleanup(self):
        """Cleanup ZMQ."""
        if self.socket:
            self.socket.close()

        time.sleep(0.5)
        if self.context:
            self.context.term()
        log.info(" ZMQ cleaned up")


class ViewportWidget(QLabel):
    """Widget for displaying rendered images from a client."""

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
        self.camera_distance = np.clip(self.camera_distance, 0.001, 300.0)

        self._camera_dirty = True
        self.request_render()

        if self.on_scale_changed:
            self.on_scale_changed(self.client_id, self.camera_distance)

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
        self.setWindowTitle("NDV Display (v3.7)")
        self.setGeometry(50, 50, 1400, 900)
        self.setWindowIcon(QIcon(str(pl.Path(__file__).parent / "ico" / "MNDV.ico")))

        # Load config
        self.config = config or load_config()

        self.port = port
        self.num_clients = 0  # No clients initially - spawned on Generate
        self.initial_width = 100  # some dummy size, should be never used
        self.initial_height = 100

        # WSL processes
        self.wsl_processes = []
        try:
            self.wsl_host_ip = get_wsl_host_ip()
            log.info(f" Detected WSL host IP: {self.wsl_host_ip}")
        except RuntimeError as e:
            log.info(f" Error detecting WSL host IP. Assuming mac/linux localhost.")
            self.wsl_host_ip = None

        # Data
        self.xyzsc_list = []
        self.current_idx = 0
        self.loaded_data = None  # Stores loaded Nd data for rebuild
        self.current_data_path = None  # Path to current data file (legacy)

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
        # Display clients spawned in _on_port_bound after ZMQ confirms port
        self.display_processes = []

        control_panel = self._create_control_panel()

        main_layout.addWidget(self.grid_widget, 3)
        main_layout.addWidget(control_panel, 1)

        # Start ZMQ server only (no clients yet)
        self.zmq_thread.start()
        log.info(" Ready - click Generate to spawn clients")

    def _spawn_display_clients(self):
        """Spawn display client processes based on config."""
        clients = self.config.get('displays', {}).get('clients', [])
        script_dir = pl.Path(__file__).parent

        for client_name in clients:
            script_path = script_dir / f"{client_name}_display_client.py"
            if script_path.exists():
                log.info(f" Spawning display client: {client_name}")
                try:
                    proc = subprocess.Popen(
                        [sys.executable, str(script_path), '--port', str(self.port), '--name', client_name],
                        cwd=str(script_dir)
                    )
                    self.display_processes.append((client_name, proc))
                except Exception as e:
                    log.warning(f" Failed to spawn {client_name}: {e}")
            else:
                log.warning(f" Display client not found: {script_path}")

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
        while len(self.wsl_processes) > num_heads:
            proc = self.wsl_processes.pop()
            killed_id = len(self.wsl_processes)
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
            self.viewports.append(vp)
            row, col = i // grid_cols, i % grid_cols
            self.grid_layout.addWidget(vp, row, col)

        # Set equal stretch for all rows and columns
        for r in range(grid_rows):
            self.grid_layout.setRowStretch(r, 1)
        for c in range(grid_cols):
            self.grid_layout.setColumnStretch(c, 1)

        # Spawn additional clients if growing
        old_count = len(self.wsl_processes)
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
            # Use localhost if WSL host IP detection failed (mac/linux)
            host_ip = self.wsl_host_ip or "localhost"
            cmd = [
                "wsl",
                "bash",
                f"{WSL_SCRIPT_PATH}/mndv_cli_starter.sh",
                str(i), str(self.initial_width), str(self.initial_height),
                host_ip, str(self.port),
            ]
            log.info(f" Starting client {i}: {' '.join(cmd)}")

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
            )
            self.wsl_processes.append(proc)
            time.sleep(0.5)  # Stagger startups
            if proc.poll() is not None:
                output, _ = proc.communicate(timeout=30)
                log.info(f" Client {i} failed to start. Output:\n{output.decode()}")

        log.info(f" Now have {len(self.wsl_processes)} clients, {len(self.viewports)} viewports")
        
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
        elif 'quit' in response:
            log.info(f" Client {client_id} acknowledged QUIT")
            self.zmq_thread.remove_client(client_id)
            self.status_label.setText(f"Clients: {self.zmq_thread._client_count}/{self.num_clients + len(self.display_processes)}")

        elif 'error' in response:
            log.info(f" Client {client_id} error: {response['error']}")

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

    def _build_rendering_cmd(self):
        """Build SET_RENDERING command from current UI state."""
        msaa_text = self.msaa_combo.currentText()
        msaa = int(msaa_text.split()[0])
        return {
            'cmd': 'SET_RENDERING',
            'msaa': msaa,
            'antialiasing': self.aa_checkbox.isChecked(),
            'aa_temporal': self.aa_temporal_checkbox.isChecked(),
            'ambient_occlusion': self.ao_checkbox.isChecked(),
            'ao_ssct': self.ao_ssct_checkbox.isChecked(),
            'post_processing': self.postproc_checkbox.isChecked(),
            'shadowing': self.shadow_checkbox.isChecked(),
            'shadow_type': self.shadow_type_combo.currentText()
        }

    def _create_control_panel(self):
        """Create control panel with tabs."""
        panel = QWidget()
        panel.setMaximumWidth(350)
        layout = QVBoxLayout()
        panel.setLayout(layout)

        title = QLabel("NDV Display (v3.7)")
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

        self.field_scale_widget = SliderWidget(FIELD_SCALE_SLIDER)
        self.field_scale_widget.value_changed.connect(self._on_field_scale_changed)
        field_layout.addWidget(self.field_scale_widget)

        self.field_color_widget = SliderWidget(FIELD_COLOR_SLIDER)
        self.field_color_widget.value_changed.connect(self._on_field_color_changed)
        field_layout.addWidget(self.field_color_widget)

        self.field_line_width_widget = SliderWidget(FIELD_LINE_WIDTH_SLIDER)
        self.field_line_width_widget.value_changed.connect(self._on_field_line_width_changed)
        field_layout.addWidget(self.field_line_width_widget)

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

        tabs.addTab(tab1, "Display")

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

        # Antialiasing
        self.aa_checkbox = QCheckBox("Antialiasing (post-process)")
        self.aa_checkbox.setChecked(False)
        self.aa_checkbox.stateChanged.connect(self._on_rendering_changed)
        render_layout.addWidget(self.aa_checkbox)

        self.aa_temporal_checkbox = QCheckBox("  Temporal AA")
        self.aa_temporal_checkbox.setChecked(False)
        self.aa_temporal_checkbox.setEnabled(False)
        self.aa_temporal_checkbox.stateChanged.connect(self._on_rendering_changed)
        render_layout.addWidget(self.aa_temporal_checkbox)

        # Ambient Occlusion
        self.ao_checkbox = QCheckBox("Ambient Occlusion")
        self.ao_checkbox.setChecked(False)
        self.ao_checkbox.stateChanged.connect(self._on_rendering_changed)
        render_layout.addWidget(self.ao_checkbox)

        self.ao_ssct_checkbox = QCheckBox("  SSCT (cone tracing)")
        self.ao_ssct_checkbox.setChecked(False)
        self.ao_ssct_checkbox.setEnabled(False)
        self.ao_ssct_checkbox.stateChanged.connect(self._on_rendering_changed)
        render_layout.addWidget(self.ao_ssct_checkbox)

        # Post Processing
        self.postproc_checkbox = QCheckBox("Post Processing")
        self.postproc_checkbox.setChecked(True)
        self.postproc_checkbox.stateChanged.connect(self._on_rendering_changed)
        render_layout.addWidget(self.postproc_checkbox)

        # Shadowing
        self.shadow_checkbox = QCheckBox("Shadows")
        self.shadow_checkbox.setChecked(False)
        self.shadow_checkbox.stateChanged.connect(self._on_rendering_changed)
        render_layout.addWidget(self.shadow_checkbox)

        shadow_type_row = QHBoxLayout()
        shadow_type_row.addWidget(QLabel("  Type:"))
        self.shadow_type_combo = QComboBox()
        self.shadow_type_combo.addItems(["PCF", "VSM"])
        self.shadow_type_combo.setCurrentIndex(0)
        self.shadow_type_combo.setEnabled(False)
        self.shadow_type_combo.currentIndexChanged.connect(self._on_rendering_changed)
        shadow_type_row.addWidget(self.shadow_type_combo)
        render_layout.addLayout(shadow_type_row)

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

    def _on_field_line_width_changed(self, send_value):
        """Handle line width slider change. Receives send_value from SliderWidget."""
        # Apply perspective factor (lines appear thinner in orthographic mode)
        is_perspective = self.perspective_checkbox.isChecked()
        line_width_factor = 1. if is_perspective else 10.
        self._broadcast_to_renderers({'cmd': 'SET_FIELD_LINE_WIDTH', 'width': send_value * line_width_factor})
        self._render_all()

    def _on_rendering_changed(self, _=None):
        """Handle any rendering setting change."""
        # Enable/disable dependent checkboxes
        aa_enabled = self.aa_checkbox.isChecked()
        self.aa_temporal_checkbox.setEnabled(aa_enabled)
        if not aa_enabled:
            self.aa_temporal_checkbox.setChecked(False)

        ao_enabled = self.ao_checkbox.isChecked()
        self.ao_ssct_checkbox.setEnabled(ao_enabled)
        if not ao_enabled:
            self.ao_ssct_checkbox.setChecked(False)

        shadow_enabled = self.shadow_checkbox.isChecked()
        self.shadow_type_combo.setEnabled(shadow_enabled)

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
            ds_dir: Path to dataset directory containing nd.pkl
        """
        ds_dir = pl.Path(ds_dir)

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

        # Load frames_info and show selection dialog (even if no frames yet)
        dialog = DatasetDialog(ds_dir, self.frames_info, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return  # User cancelled

        result = dialog.get_result()
        if result is None:
            return

        frames_id, n_rot, n_steps, generate_new = result
        self.current_frames_id = frames_id

        # Update UI with selected params
        self.n_rot_input.setText(str(n_rot))
        self.n_steps_input.setText(str(n_steps))

        # Broadcast samples file info to display clients
        samples_path = ds_dir / 'samples.pkl'
        if samples_path.exists():
            # Convert numpy arrays in labels to lists for JSON serialization
            labels = {}
            for k, v in data.get('labels', {}).items():
                if hasattr(v, 'tolist'):
                    labels[k] = v.tolist()
                else:
                    labels[k] = v
            self._broadcast_to_displays({
                'type': 'LOAD_SAMPLES',
                'samples_file': 'samples.pkl',
                'data_dir': str(ds_dir),
                'labels': labels
            })
            log.info(f" Broadcast samples file to displays: samples.pkl")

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

        # Rebuild clients/viewports if count changed
        self._rebuild_clients(num_heads)

        # Build frames if needed, or set up UI for existing frames
        if generate_new:
            self._build_frames()
        else:
            # Set up UI for existing frames
            num_frames = n_rot * n_steps
            self.xyzsc_list = list(range(num_frames))
            self.array_slider.setRange(0, num_frames - 1)
            self.array_slider.setValue(0)

        # Wait for clients to connect
        expected_clients = num_heads + len(self.display_processes)
        if self.zmq_thread._client_count < expected_clients:
            log.info(f" Waiting for {expected_clients} clients to connect ({num_heads} renderers + {len(self.display_processes)} displays)...")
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

    def _build_frames(self):
        """Build frame projections for current dataset and frames_id.

        Generates one projection file per (head, norm_mode) combination
        in the frames_{frames_id}/ subdirectory.
        """
        if self.loaded_data is None or self.current_ds_dir is None:
            log.info(" No dataset loaded, cannot build frames")
            return

        data = self.loaded_data
        num_heads = data['n_heads']
        heads = data['heads']
        colors_dict = data.get('colors', {})

        # Get parameters from UI
        n_rot = int(self.n_rot_input.text() or "10")
        n_steps = int(self.n_steps_input.text() or "180")
        num_frames = n_rot * n_steps

        # Ensure we have a frames_id
        if self.current_frames_id is None:
            self.current_frames_id = nd_data.get_next_frames_id(self.frames_info)

        frames_id = self.current_frames_id
        all_norms = nd_data.get_available_norms()

        log.info(f" Building frames #{frames_id}: {n_rot}x{n_steps}={num_frames} frames, "
                 f"{num_heads} heads, norms={all_norms}")

        # Create frames subdirectory
        frames_dir = nd_data.ensure_frames_subdir(self.current_ds_dir, frames_id)

        for head_idx, head_data in enumerate(heads):
            log.info(f" Processing head {head_idx}...")

            x_nd = head_data['points']
            f_nd = head_data['fields']
            q_nd = head_data.get('charges', {})

            colors_dict_h = colors_dict.copy()
            for q_name, q_arr in q_nd.items():
                cols = nd_data.charge_color_scale(q_arr)
                colors_dict_h[q_name] = cols

            # Generate projection for each norm type
            for norm_mode in all_norms:
                frame_path = nd_data.get_frame_filepath(
                    self.current_ds_dir, frames_id, head_idx, norm_mode
                )

                if frame_path.is_file():
                    log.info(f" Skipping existing: h{head_idx:03d}_{norm_mode}.pkl")
                    continue

                # Normalize Nd data BEFORE projection
                x_nd_norm, f_nd_norm = nd_data.normalize_nd_data(x_nd, f_nd, norm_mode)

                # Project normalized Nd -> 3D frames
                log.info(f" Projecting head {head_idx} with norm={norm_mode}...")
                frames = nd_data.project_to_frames(x_nd_norm, f_nd_norm,
                                                   n_rot, n_steps,
                                                   colors_dict_h)

                # Save frame file
                nd_data.save_frames(frame_path, frames)
                log.info(f" Saved h{head_idx:03d}_{norm_mode}.pkl")

        # Update frames_info
        self.frames_info[frames_id] = {
            'n_rot': n_rot,
            'n_steps': n_steps,
            'n_heads': num_heads
        }
        nd_data.save_frames_info(self.current_ds_dir, self.frames_info)

        # Update UI
        self.xyzsc_list = list(range(num_frames))
        self.array_slider.setRange(0, num_frames - 1)
        self.array_slider.setValue(0)

        log.info(f" Generated {len(all_norms)} norms × {num_heads} heads = "
                 f"{len(all_norms) * num_heads} files in frames_{frames_id:05d}/")

    def _load_norm_frames(self):
        """Tell clients to load frames for the currently selected norm mode."""
        if self.loaded_data is None or self.current_ds_dir is None:
            return

        if self.current_frames_id is None:
            log.warning(" No frames_id set, cannot load frames")
            return

        num_heads = self.loaded_data['n_heads']
        norm_mode = self.norm_mode_combo.currentText()
        frames_id = self.current_frames_id

        log.info(f" Loading frames #{frames_id} norm={norm_mode} for {num_heads} heads")

        # Get relative path from script directory to frame files
        script_dir = pl.Path(__file__).parent
        for head_idx in range(num_heads):
            frame_path = nd_data.get_frame_filepath(
                self.current_ds_dir, frames_id, head_idx, norm_mode
            )
            # Convert to path relative to script directory
            try:
                relative_path = frame_path.relative_to(script_dir)
            except ValueError:
                # Path is not under script_dir, use absolute
                relative_path = frame_path

            self.zmq_thread.send_command(head_idx, {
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

        for i, proc in enumerate(self.wsl_processes):
            if proc.poll() is not None:
                output, _ = proc.communicate(timeout=30)
                log.info(f" Client {i} output:\n{output.decode()}")

        # Stop ZMQ (sends QUIT to clients)
        self.zmq_thread.stop()
        self.zmq_thread.wait(3000)  # Wait up to 3s

        # Terminate WSL processes
        for proc in self.wsl_processes:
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

        parser = argparse.ArgumentParser(description='NDV Display Host')
        parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='ZMQ port')
        args = parser.parse_args()

        log.info("=" * 60)
        log.info("NDV Display Host v3.7")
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

