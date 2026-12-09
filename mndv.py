"""
NDV Display is built as a Qt ZMQ Host for Open3D based Render Clients.

Acts as ZMQ ROUTER server on port 5555.
Spawns WSL client processes and manages dynamic viewport grid.
"""

import sys
import argparse
import logging

import pathlib as pl
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, QGridLayout)
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QIcon

import yaml
import traceback

from mndv_utils import ThrottledSender, AutoFPSController
from mndv_zmq import ZMQHostThread, get_wsl_host_ip, to_wsl_path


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
    DEFAULT_PORT, FRAME_INDEX_THROTTLE_MS,
)

from mndv_host.common import (SCRIPT_DIR, _read_child_output)
from mndv_host.clients import ClientsMixin
from mndv_host.filters import FiltersMixin
from mndv_host.panel import PanelMixin
from mndv_host.controls import ControlsMixin
from mndv_host.data_io import DataMixin


class MainWindow(ClientsMixin, FiltersMixin, PanelMixin, ControlsMixin, DataMixin, QMainWindow):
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

        # Render-head processes (WSL on Windows, native on macOS/Linux)
        self.wsl_processes = []
        self.wsl_host_ip = None
        self.wsl_script_dir = None
        if sys.platform == 'win32':
            self.wsl_script_dir = to_wsl_path(SCRIPT_DIR)
            log.info(f" WSL script dir: {self.wsl_script_dir}")
            try:
                self.wsl_host_ip = get_wsl_host_ip()
                log.info(f" Detected WSL host IP: {self.wsl_host_ip}")
            except RuntimeError:
                log.info(" No WSL adapter IP found; WSL heads will use localhost (mirrored networking).")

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

    def closeEvent(self, event):
        """Handle close - shutdown clients."""
        log.info(" Closing - shutting down clients...")

        for i, proc in enumerate(self.wsl_processes):
            if proc.poll() is not None:
                log.info(f" Client {i} had exited (code {proc.returncode}). Output:\n{_read_child_output(proc)}")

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
        # Uncaught exceptions (incl. in Qt slots) go to host.log instead of only the terminal
        sys.excepthook = lambda *ei: log.critical("Uncaught exception", exc_info=ei)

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

