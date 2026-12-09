"""Unified Sample Display Client for MNDV.

One process, kind-based dispatch. The host's `LOAD_SAMPLES` only points at
the samples file (`samples.npz`); this client loads it, reads
`sample_display_kind` from the namespaced schema (see
`external/sample_display.py`), looks the kind up in
`mndv_constants.KIND_RENDERERS`, and swaps a `QStackedWidget` to the matching
renderer panel.

Adding a new sample kind:
    1. Add a row to `KIND_RENDERERS` in `mndv_constants.py`.
    2. Implement the renderer class in this file (extend `BaseRenderer`).

The renderer dispatch table at the bottom of this file is built from
`KIND_RENDERERS` by `globals()[cls_name]`, so the names must match.

Usage:
    python display_client.py --port 5555 --name display
"""

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

import zmq

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QApplication, QLabel,
    QStackedWidget, QVBoxLayout, QWidget,
)


from mndv_constants import KIND_RENDERERS


log = None  # set in main()


# =============================================================================
# Logging
# =============================================================================

def setup_logger(name="display"):
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"log_display_{name}.log"

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
    logger.addHandler(fh)  # file only; the host captures raw stdout/stderr in logs/display_<name>.out
    # Renderer modules (mndv_display.*) log via the package logger -> same file.
    pkg_logger = logging.getLogger("mndv_display")
    pkg_logger.setLevel(logging.DEBUG)
    pkg_logger.addHandler(fh)
    return logger


# =============================================================================
# ZMQ thread (DEALER → host ROUTER) — same shape as image_display_client.py
# =============================================================================

class ZMQDisplayClient(QThread):
    message_received = pyqtSignal(dict)
    connected = pyqtSignal(str)

    def __init__(self, port, client_name, parent=None):
        super().__init__(parent)
        self.port = port
        self.client_name = client_name
        self.client_id = f"display-{self.client_name}"
        self.running = True
        self.context = None
        self.socket = None

    def run(self):
        log.info(f"ZMQ thread starting, connecting to port {self.port}")
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.DEALER)
        self.socket.setsockopt(zmq.IDENTITY, self.client_id.encode())
        self.socket.setsockopt(zmq.SNDHWM, 0)
        self.socket.setsockopt(zmq.RCVHWM, 0)
        self.socket.connect(f"tcp://127.0.0.1:{self.port}")

        log.info(f"Registering as '{self.client_id}'")
        self._send({'type': 'REGISTER_DISP'})
        self.connected.emit(f"localhost:{self.port}")

        while self.running:
            try:
                if self.socket.poll(100):
                    msg = self.socket.recv_json()
                    log.debug(f"Received: {msg}")
                    response = {'ok': True}
                    cmd = msg.get('type', msg.get('cmd', ''))
                    if cmd == 'QUIT':
                        response['quit'] = True
                    elif cmd == 'PING':
                        response['msg'] = 'pong'
                    self._send(response)
                    self.message_received.emit(msg)
            except zmq.ZMQError as e:
                log.warning(f"ZMQ error, stopping: {e}\n{traceback.format_exc()}")
                break
            except json.JSONDecodeError as e:
                log.warning(f"JSON decode error: {e}\n{traceback.format_exc()}")
            except Exception as e:
                log.error(f"Unexpected error: {e}\n{traceback.format_exc()}")

        if self.socket:
            self.socket.close()
        if self.context:
            self.context.term()
        log.info("ZMQ thread stopped")

    def _send(self, msg_dict):
        msg_dict['client_id'] = self.client_id
        if self.socket:
            try:
                self.socket.send_json(msg_dict, zmq.NOBLOCK)
            except zmq.ZMQError:
                pass

    def stop(self):
        self.running = False


# Renderers live in mndv_display/ (one per file). _build_dispatch() resolves the class
# names in KIND_RENDERERS via globals(), so these imports are load-bearing.
from mndv_display.base import BaseRenderer, _load_npz_dict, _load_nd_pickle  # noqa: F401
from mndv_display.generic import GenericRenderer  # noqa: F401
from mndv_display.tabular import TabularClassificationRenderer  # noqa: F401
from mndv_display.text import TextClassificationRenderer  # noqa: F401
from mndv_display.timeseries import TimeSeriesRegressionRenderer  # noqa: F401


# =============================================================================
# Renderer dispatch table — built from KIND_RENDERERS
# =============================================================================

def _build_dispatch():
    out = {}
    for kind, cls_name in KIND_RENDERERS.items():
        cls = globals().get(cls_name)
        if cls is None:
            log.warning(f"KIND_RENDERERS: class {cls_name!r} for kind {kind!r} not found")
            continue
        out[kind] = cls
    return out


# =============================================================================
# Main window
# =============================================================================

class DisplayClient(QWidget):
    def __init__(self, zmq_port=5555, client_name="display"):
        super().__init__()
        self.client_name = client_name
        self.setWindowTitle(f"Sample Display [{client_name}]")
        self.setMinimumSize(420, 480)
        ico = Path(__file__).parent / "ico" / "MNDV.ico"
        if ico.exists():
            self.setWindowIcon(QIcon(str(ico)))

        self.dispatch = _build_dispatch()
        self.renderers: dict[str, BaseRenderer] = {}
        self.active_kind = None

        self._init_ui()

        self.zmq_thread = ZMQDisplayClient(zmq_port, client_name)
        self.zmq_thread.message_received.connect(self._on_message)
        self.zmq_thread.connected.connect(self._on_connected)
        self.zmq_thread.start()

    # ----- UI -----

    def _init_ui(self):
        layout = QVBoxLayout(self)

        self.connection_label = QLabel("Connecting…")
        self.connection_label.setStyleSheet("color: orange;")
        layout.addWidget(self.connection_label)

        self.kind_label = QLabel("kind: —")
        self.kind_label.setStyleSheet("color: #888;")
        layout.addWidget(self.kind_label)

        self.stack = QStackedWidget()
        # Idle placeholder shown until LOAD_SAMPLES arrives.
        self._idle_panel = QLabel("Waiting for sample data…")
        self._idle_panel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._idle_panel.setStyleSheet("color: #888;")
        self.stack.addWidget(self._idle_panel)
        layout.addWidget(self.stack, 1)

    # ----- ZMQ message handling -----

    def _on_connected(self, addr):
        log.info(f"Connected to {addr}")
        self.connection_label.setText(f"Connected to {addr}")
        self.connection_label.setStyleSheet("color: green;")

    def _on_message(self, msg):
        msg_type = msg.get('type')
        log.debug(f"Message: type={msg_type}")

        if msg_type == 'QUIT':
            log.info("QUIT received")
            QTimer.singleShot(300, self.close)

        elif msg_type == 'LOAD_SAMPLES':
            self._handle_load(msg)

        elif msg_type == 'CLEAR_SAMPLES':
            self._handle_clear()

        elif msg_type == 'POINT_QUERY':
            self._handle_point(msg)

        else:
            log.debug(f"Ignoring message type: {msg_type}")

    def _handle_load(self, msg):
        samples_file = msg.get('samples_file')
        data_dir = msg.get('data_dir')
        labels = msg.get('labels') or {}

        if not samples_file or not data_dir:
            log.warning(f"LOAD_SAMPLES: missing samples_file/data_dir ({msg})")
            self._show_idle("Bad LOAD_SAMPLES (missing fields)")
            return

        samples_path = Path(data_dir) / samples_file
        if not samples_path.exists():
            log.info(f"LOAD_SAMPLES: {samples_path} missing — entering idle state")
            self._show_idle(f"No samples file at {samples_path.name}")
            return

        # Kind dispatch lives in the file. Only namespaced .npz (with
        # sample_display_kind) reaches a renderer; legacy .pkl loads are
        # ignored here (they belong to deprecated display clients).
        if samples_path.suffix.lower() != '.npz':
            log.info(f"Ignoring non-npz samples file: {samples_path.name}")
            self._show_idle(f"Unsupported file type: {samples_path.name}")
            return

        try:
            data = _load_npz_dict(samples_path)
        except Exception as e:
            log.error(f"Failed to load {samples_path}: {e}\n{traceback.format_exc()}")
            self._show_idle("Failed to load samples (see log)")
            return

        # Co-load nd.pkl from the same dir so renderers can reach
        # per-point charges (heatmaps etc) without a separate broadcast.
        nd_path = Path(data_dir) / 'nd.pkl'
        nd_data = _load_nd_pickle(nd_path) if nd_path.exists() else None
        if nd_data is None:
            log.info(f"{nd_path.name}: not loaded — renderers needing charges will be limited")

        kind_arr = data.get('sample_display_kind')
        kind = str(kind_arr) if kind_arr is not None else None
        if kind is None:
            log.info(f"{samples_path.name}: no sample_display_kind — falling back to generic")
            kind = 'generic'

        cls = self.dispatch.get(kind)
        if cls is None:
            log.warning(f"Unknown kind {kind!r} in {samples_path.name} — falling back to generic")
            cls = self.dispatch.get('generic', GenericRenderer)
            kind = 'generic'

        renderer = self._get_or_create_renderer(kind, cls)
        renderer.attach(data, labels, data_dir, nd_data=nd_data)
        self._activate(kind, renderer)

    def _handle_clear(self):
        log.info("CLEAR_SAMPLES")
        for r in self.renderers.values():
            r.clear()
        self._show_idle("Samples cleared")

    def _handle_point(self, msg):
        if self.active_kind is None:
            return
        renderer = self.renderers.get(self.active_kind)
        if renderer is None:
            return
        renderer.display_point(int(msg.get('point_id', -1)),
                               int(msg.get('head', 0)))

    # ----- renderer activation -----

    def _get_or_create_renderer(self, kind, cls):
        if kind not in self.renderers:
            r = cls()
            self.renderers[kind] = r
            self.stack.addWidget(r)
        return self.renderers[kind]

    def _activate(self, kind, renderer):
        self.active_kind = kind
        self.kind_label.setText(f"kind: {kind}")
        self.kind_label.setStyleSheet("color: #4a4;")
        self.stack.setCurrentWidget(renderer)

    def _show_idle(self, message):
        self.active_kind = None
        self.kind_label.setText("kind: —")
        self.kind_label.setStyleSheet("color: #888;")
        self._idle_panel.setText(message)
        self.stack.setCurrentWidget(self._idle_panel)

    # ----- shutdown -----

    def closeEvent(self, event):
        log.info("Closing display client…")
        self.zmq_thread.stop()
        self.zmq_thread.wait()
        log.info("Display client closed")
        super().closeEvent(event)


def main():
    global log
    parser = argparse.ArgumentParser(description='Unified Sample Display Client for MNDV')
    parser.add_argument('--port', type=int, default=5555,
                        help='ZMQ port to connect to (default: 5555)')
    parser.add_argument('--name', type=str, default='display',
                        help='Client name (default: display)')
    args = parser.parse_args()

    log = setup_logger(args.name)
    log.info("=" * 50)
    log.info(f"Display client starting: name={args.name}, port={args.port}")
    log.info(f"Registered kinds: {sorted(KIND_RENDERERS.keys())}")

    app = QApplication(sys.argv)
    window = DisplayClient(zmq_port=args.port, client_name=args.name)
    window.show()
    log.info("Window shown, entering event loop")
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
