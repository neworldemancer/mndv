"""Image Display Client for MNDV.

Standalone process that displays original sample images when points are queried.
Connects to MNDV ZMQ ROUTER server as a DEALER client.

Usage:
    python image_display_client.py --port 5555 --name image
"""

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
import traceback

import numpy as np
import zmq


# =============================================================================
# Logging Setup
# =============================================================================

def setup_logger(name="image_display"):
    """Setup logger with file and console output."""
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    
    log_file = log_dir / f"log_display_{name}.log"
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    # File handler
    fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
    logger.addHandler(fh)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(asctime)s | %(message)s', datefmt='%H:%M:%S'))
    logger.addHandler(ch)
    
    return logger


log = None  # Global logger, initialized in main()

# Top-level keys in samples.pkl this client can render. Host stamps each
# LOAD_SAMPLES with `available_keys`; we no-op if there's no intersection.
# See tasks/todo_display_types_spec.md §6.
TRIGGER_KEYS = {'images'}

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGroupBox, QSizePolicy
)
from PyQt6.QtGui import QImage, QPixmap, QIcon
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer


class SamplesLoadWorker(QThread):
    """Worker thread to load pickle files without blocking UI."""

    loaded = pyqtSignal(dict)  # Emits loaded data dict
    error = pyqtSignal(str)    # Emits error message

    def __init__(self, file_path: str, parent=None):
        super().__init__(parent)
        self.file_path = file_path

    def run(self):
        try:
            with open(self.file_path, 'rb') as f:
                data = pickle.load(f)
            self.loaded.emit(data)
        except Exception as e:
            self.error.emit(str(e))


class ZMQDisplayClient(QThread):
    """Thread to communicate with MNDV via ZMQ DEALER socket."""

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
        self.socket.setsockopt(zmq.SNDHWM, 0)  # No send high-water mark
        self.socket.setsockopt(zmq.RCVHWM, 0)  # No recv high-water mark

        self.socket.connect(f"tcp://127.0.0.1:{self.port}")

        # Register with server
        log.info(f"Registering as '{self.client_id}'")
        self._send({'type': 'REGISTER_DISP'})

        self.connected.emit(f"localhost:{self.port}")

        while self.running:
            try:
                if self.socket.poll(100):  # 100ms timeout
                    msg = self.socket.recv_json()
                    log.debug(f"Received: {msg}")
                    response = {'ok': True}
                    cmd = msg.get('type', msg.get('cmd', ''))
                    if 'QUIT' == cmd:
                        response['quit'] = True
                    elif cmd == 'PING':
                        response['msg'] = 'pong'
                    self._send(response)

                    self.message_received.emit(msg)

            except zmq.ZMQError as e:
                tb = traceback.format_exc()
                log.warning(f'ZMQ error, stopping: {e} \n"""\n{tb}\n"""')
                break
            except json.JSONDecodeError as e:
                tb = traceback.format_exc()
                log.warning(f'JSON decode error: {e}\n"""\n{tb}\n"""')
            except Exception as e:
                tb = traceback.format_exc()
                log.error(f'Unexpected error: {e}\n"""\n{tb}\n"""')

        if self.socket:
            self.socket.close()
        if self.context:
            self.context.term()
        log.info("ZMQ thread stopped")

    def _send(self, msg_dict):
        """Send message to server."""
        msg_dict['client_id'] = self.client_id  # full "display-{name}" form

        if self.socket:
            try:
                self.socket.send_json(msg_dict, zmq.NOBLOCK)
            except zmq.ZMQError:
                pass
            except zmq.Again:
                log.error(f"ZMQ send failed (socket not ready): {msg_dict}")
                pass

    def stop(self):
        self.running = False


class ImageDisplayClient(QWidget):
    """Widget to display sample images for queried points."""

    def __init__(self, zmq_port=5555, client_name="image", parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Sample Image Viewer [{client_name}]")
        self.setMinimumSize(300, 400)
        self.setWindowIcon(QIcon(str(Path(__file__).parent / "ico" / "MNDV.ico")))

        # Data storage
        self.samples_data = None
        self.samples_file = None
        self.data_dir = None
        self.labels_data = None
        self._load_worker = None  # Background loader thread

        self._init_ui()

        # Start ZMQ client
        self.zmq_thread = ZMQDisplayClient(zmq_port, client_name)
        self.zmq_thread.message_received.connect(self._on_message)
        self.zmq_thread.connected.connect(self._on_connected)
        self.zmq_thread.start()

    def _init_ui(self):
        """Initialize the UI."""
        layout = QVBoxLayout(self)

        # Connection status
        self.connection_label = QLabel("Connecting...")
        self.connection_label.setStyleSheet("color: orange;")
        layout.addWidget(self.connection_label)

        # Info group
        info_group = QGroupBox("Point Info")
        info_layout = QVBoxLayout(info_group)

        self.point_id_label = QLabel("Point ID: --")
        self.head_label = QLabel("Head: --")
        self.labels_label = QLabel("Labels: --")
        self.labels_label.setWordWrap(True)

        info_layout.addWidget(self.point_id_label)
        info_layout.addWidget(self.head_label)
        info_layout.addWidget(self.labels_label)

        layout.addWidget(info_group)

        # Images group
        images_group = QGroupBox("Sample Images")
        images_layout = QHBoxLayout(images_group)

        # Original image
        orig_layout = QVBoxLayout()
        self.orig_title = QLabel("Original")
        self.orig_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.orig_image = QLabel()
        self.orig_image.setMinimumSize(140, 140)
        self.orig_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.orig_image.setStyleSheet("border: 1px solid gray; background: black;")
        self.orig_image.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        orig_layout.addWidget(self.orig_title)
        orig_layout.addWidget(self.orig_image, 1)
        images_layout.addLayout(orig_layout)

        # Zoomed image
        zoom_layout = QVBoxLayout()
        self.zoom_title = QLabel("Zoomed")
        self.zoom_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_image = QLabel()
        self.zoom_image.setMinimumSize(140, 140)
        self.zoom_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_image.setStyleSheet("border: 1px solid gray; background: black;")
        self.zoom_image.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        zoom_layout.addWidget(self.zoom_title)
        zoom_layout.addWidget(self.zoom_image, 1)
        images_layout.addLayout(zoom_layout)

        layout.addWidget(images_group, 1)

        # Status
        self.status_label = QLabel("No samples loaded")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status_label)

    def _on_connected(self, addr):
        """Handle ZMQ connection."""
        log.info(f"Connected to {addr}")
        self.connection_label.setText(f"Connected to {addr}")
        self.connection_label.setStyleSheet("color: green;")

    def _on_message(self, msg):
        """Handle incoming ZMQ message."""
        msg_type = msg.get('type')
        log.info(f"Message received: type={msg_type}")

        if msg_type == 'QUIT':
            log.info("Quit requested, closing window")
            # wait 0.3s
            QTimer.singleShot(300, self.close)  # Delay close to allow response to be sent

        elif msg_type == 'LOAD_SAMPLES':
            # Skip if this dataset has no key our display knows how to render
            # (see tasks/todo_display_types_spec.md §6). When `available_keys`
            # is absent (legacy host) we accept — backwards-compat.
            available_keys = msg.get('available_keys')
            if available_keys is not None:
                if not (TRIGGER_KEYS & set(available_keys)):
                    log.info(f"Skip LOAD_SAMPLES: available_keys={available_keys} no overlap with {TRIGGER_KEYS}")
                    self.clear_samples()
                    return
            samples_file = msg.get('samples_file')
            data_dir = msg.get('data_dir')
            labels = msg.get('labels')
            log.info(f"Load samples: file={samples_file}, dir={data_dir}, labels={list(labels.keys()) if labels else None}")
            self.load_samples(samples_file, data_dir, labels)

        elif msg_type == 'CLEAR_SAMPLES':
            log.info("Clear samples requested")
            self.clear_samples()

        elif msg_type == 'POINT_QUERY':
            point_id = msg.get('point_id', -1)
            head = msg.get('head', 0)
            log.info(f"Point query: id={point_id}, head={head}")
            self.display_point(msg)

        else:
            log.warning(f"Unknown message type: {msg_type}: {msg}")

    def load_samples(self, samples_file: str, data_dir: str, labels: dict = None):
        """Load samples file for image display (non-blocking, uses background thread)."""
        self.labels_data = labels

        if not samples_file:
            log.warning("No samples file specified")
            self.samples_data = None
            self.samples_file = None
            self.status_label.setText("No samples file specified")
            return False

        samples_path = Path(data_dir) / samples_file
        log.info(f"Loading samples from: {samples_path}")

        if not samples_path.exists():
            log.error(f"Samples file not found: {samples_path}")
            self.samples_data = None
            self.samples_file = None
            self.status_label.setText(f"Samples file not found: {samples_file}")
            return False

        # Store path info for when load completes
        self._pending_samples_file = samples_file
        self._pending_data_dir = data_dir

        # Show loading status
        self.status_label.setText(f"Loading: {samples_file}...")

        # Cancel any existing load
        if self._load_worker is not None and self._load_worker.isRunning():
            self._load_worker.terminate()
            self._load_worker.wait()

        # Start background load
        self._load_worker = SamplesLoadWorker(str(samples_path))
        self._load_worker.loaded.connect(self._on_samples_loaded)
        self._load_worker.error.connect(self._on_samples_load_error)
        self._load_worker.start()
        return True

    def _on_samples_loaded(self, data: dict):
        """Handle successful background load."""
        self.samples_data = data
        self.samples_file = self._pending_samples_file
        self.data_dir = self._pending_data_dir

        n_samples = self.samples_data.get('n_samples', 0)
        dataset = self.samples_data.get('dataset', 'unknown')
        indices = self.samples_data.get('indices', [])
        has_images = 'images' in self.samples_data
        has_zoomed = 'images_zoomed' in self.samples_data

        log.info(f"Loaded: dataset={dataset}, n_samples={n_samples}, indices={len(indices)}, has_images={has_images}, has_zoomed={has_zoomed}")
        if has_images:
            img_shape = self.samples_data['images'].shape
            log.info(f"  images shape: {img_shape}")

        self.status_label.setText(f"Loaded: {dataset} ({n_samples} samples)")

    def _on_samples_load_error(self, error_msg: str):
        """Handle background load error."""
        log.error(f"Error loading samples: {error_msg}")
        self.samples_data = None
        self.samples_file = None
        self.status_label.setText(f"Error loading samples: {error_msg}")

    def clear_samples(self):
        """Clear loaded samples data."""
        self.samples_data = None
        self.samples_file = None
        self.data_dir = None
        self.labels_data = None
        self._clear_display()
        self.status_label.setText("No samples loaded")

    def _clear_display(self):
        """Clear the image display."""
        self.point_id_label.setText("Point ID: --")
        self.head_label.setText("Head: --")
        self.labels_label.setText("Labels: --")
        self.orig_image.clear()
        self.zoom_image.clear()

    def display_point(self, point_info: dict):
        """Display sample image for a queried point."""
        point_id = point_info.get('point_id', -1)
        head = point_info.get('head', 0)
        client_id = point_info.get('client_id', -1)

        log.debug(f"display_point: point_id={point_id}, head={head}, client_id={client_id}")

        # Update point info
        original_point_id = self.samples_data['indices'][point_id] if (
                self.samples_data and
                'indices' in self.samples_data and
                point_id >= 0 and
                point_id < len(self.samples_data['indices'])
        ) else None
        original_point_id_str = str(original_point_id) if original_point_id is not None else "N/A"
        self.point_id_label.setText(f"Point ID: {point_id},"
                                    f" original ID: {original_point_id_str}")
        self.head_label.setText(f"Head: {head}" + (f" (client {client_id})" if client_id != -1 else ""))

        # Update labels
        if self.labels_data and point_id >= 0:
            label_parts = []
            for label_name, label_vals in self.labels_data.items():
                if isinstance(label_vals, np.ndarray):
                    label_vals = label_vals.tolist()
                if point_id < len(label_vals):
                    label_parts.append(f"{label_name}: {label_vals[point_id]}")
            self.labels_label.setText("Labels: " + ", ".join(label_parts) if label_parts else "Labels: --")
        else:
            self.labels_label.setText("Labels: --")

        # Display images
        if point_id < 0:
            log.debug("point_id < 0, clearing images")
            self.orig_image.clear()
            self.zoom_image.clear()
            return

        if self.samples_data is None:
            log.warning("No samples loaded - cannot display image")
            self.status_label.setText("No samples loaded - cannot display image")
            return

        # Find point in samples curerntly - all pints in display are in the sampeles subset, so indexing isnt via orioginal dataset index.
        # original index will just be printed

        # Get and display images
        images = self.samples_data.get('images')
        images_zoomed = self.samples_data.get('images_zoomed')

        if images is None:
            log.error("No 'images' key in samples data")
            self.status_label.setText("No images in samples data")
            return

        try:
            orig_img = images[point_id]
            log.debug(f"Displaying original image: shape={orig_img.shape}, dtype={orig_img.dtype}, range=[{orig_img.min():.3f}, {orig_img.max():.3f}]")
            self._display_image(orig_img, self.orig_image)

            if images_zoomed is not None:
                zoom_img = images_zoomed[point_id]
                log.debug(f"Displaying zoomed image: shape={zoom_img.shape}")
                self._display_image(zoom_img, self.zoom_image)
            else:
                log.debug("No zoomed images available")
                self.zoom_image.clear()

            dataset = self.samples_data.get('dataset', 'unknown')
            self.status_label.setText(f"Showing point {point_id} from {dataset}")
            log.info(f"Displayed point {point_id} from {dataset}")

        except Exception as e:
            log.error(f"Error displaying image: {e}", exc_info=True)
            self.status_label.setText(f"Error displaying image: {e}")

    def _display_image(self, img_array: np.ndarray, label: QLabel):
        """Display a numpy array as an image in a QLabel."""
        if img_array.max() <= 1.0:
            img_array = (img_array * 255).astype(np.uint8)
        else:
            img_array = img_array.astype(np.uint8)

        h, w = img_array.shape
        # Need to copy array data for QImage
        img_copy = np.ascontiguousarray(img_array)
        qimg = QImage(img_copy.data, w, h, w, QImage.Format.Format_Grayscale8)

        label_size = label.size()
        scale = min(label_size.width() / w, label_size.height() / h, 5)
        new_w, new_h = int(w * scale), int(h * scale)

        pixmap = QPixmap.fromImage(qimg).scaled(
            new_w, new_h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation
        )
        label.setPixmap(pixmap)

    def closeEvent(self, event):
        """Clean up ZMQ thread on close."""
        log.info("Closing display client...")
        self.zmq_thread.stop()
        self.zmq_thread.wait()
        log.info("Display client closed")
        super().closeEvent(event)


def main():
    global log
    
    parser = argparse.ArgumentParser(description='Image Display Client for MNDV')
    parser.add_argument('--port', type=int, default=5555,
                        help='ZMQ port to connect to (default: 5555)')
    parser.add_argument('--name', type=str, default='image',
                        help='Client name for identification (default: image)')
    args = parser.parse_args()

    log = setup_logger(args.name)
    log.info("=" * 50)
    log.info(f"Image Display Client starting: name={args.name}, port={args.port}")

    app = QApplication(sys.argv)
    window = ImageDisplayClient(zmq_port=args.port, client_name=args.name)
    window.show()
    
    log.info("Window shown, entering event loop")
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
