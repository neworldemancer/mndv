"""
NDV Display is built as a Qt ZMQ Host for Open3D based Render Clients.

Acts as ZMQ ROUTER server on port 5555.
Spawns WSL client processes and manages dynamic viewport grid.

v3.7.qt_zmq - Host mode (spawns and manages clients)
- Dynamic grid layout based on number of heads
- Auto-detect WSL host IP from ipconfig
- Multi-head data generation with distinct colors per head
"""

import sys
import time
import subprocess
import re
import math
from dataclasses import field

import numpy as np
import zmq
import pathlib as pl
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QGridLayout, QLabel, QPushButton,
                             QSlider, QGroupBox, QCheckBox, QComboBox, QTabWidget,
                             QLineEdit, QFileDialog)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage, QIntValidator

import random
import mndv_3_7_data as nd_data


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

        # Empty line ends section
        if in_wsl_section and line.strip() == '':
            pass

        # Look for IPv4 in WSL section
        if in_wsl_section and 'IPv4 Address' in line:
            # Extract IP: "   IPv4 Address. . . . . . . . . . . : 172.19.208.1"
            match = re.search(r':\s*(\d+\.\d+\.\d+\.\d+)', line)
            if match:
                return match.group(1)

    raise RuntimeError("Could not find WSL adapter IP in ipconfig output")


# Config
DEFAULT_PORT = 5555
NUM_CLIENTS = 4
N_POINTS = 50_000
WSL_SCRIPT_PATH = "/mnt/d/development/Transformer_MSU_scripts"

# Slider constants
DEFAULT_BACKGROUND = np.array([0.1, 0.1, 0.1])
POINT_SIZE_SLIDER_MIN = 1
POINT_SIZE_SLIDER_MAX = 300
POINT_SIZE_SLIDER_DEFAULT = 20  # Represents 1.0x multiplier


class ZMQHostThread(QThread):
    """Thread for ZMQ ROUTER server."""

    client_registered = pyqtSignal(int, int, int)  # client_id, width, height
    image_received = pyqtSignal(int, bytes, tuple, float)  # client_id, data, shape, render_ms
    response_received = pyqtSignal(int, dict)  # client_id, response

    def __init__(self, port=DEFAULT_PORT):
        super().__init__()
        self.port = port
        self.ip = '127.0.0.1'

        try:
            self.ip = get_wsl_host_ip()
        except RuntimeError:
            pass

        self.running = False
        self.context = None
        self.socket = None
        self.clients = {}  # identity -> client_id
        self.pending_commands = {}  # client_id -> list of commands

        # Queue monitoring
        self.in_flight = {}  # client_id -> count of sent commands awaiting response
        self.total_sent = 0
        self.total_received = 0
        self._last_log_time = 0

        # In-flight tracking for debugging (load shedding disabled - render gating handles backpressure)
        self._in_flight_history = []  # Last N total in_flight values
        self._in_flight_history_max = 10
        self._in_flight_threshold = 15  # For stats display only

    def run(self):
        """Run ZMQ server loop."""
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.ROUTER)

        self.socket.setsockopt(zmq.SNDHWM, 0)  # No send high-water mark
        self.socket.setsockopt(zmq.RCVHWM, 0)  # No recv high-water mark

        self.socket.bind(f"tcp://{self.ip}:{self.port}")
        self.socket.setsockopt(zmq.SNDHWM, 0)  # No send high-water mark
        self.socket.setsockopt(zmq.RCVHWM, 0)  # No recv high-water mark

        print(f"[HOST] ZMQ ROUTER listening on port {self.port}")

        self.running = True
        while self.running:
            try:
                if self.socket.poll(100):  # 100ms timeout
                    # ROUTER receives: [identity, empty, message]
                    frames = self.socket.recv_multipart()
                    if len(frames) >= 2:
                        identity = frames[0]
                        message = frames[-1]

                        try:
                            data = message.decode('utf-8')
                            import json
                            msg = json.loads(data)
                            self._handle_message(identity, msg)
                        except Exception as e:
                            print(f"[HOST] Parse error: {e}")

            except Exception as e:
                if self.running:
                    print(f"[HOST] Error: {e}")

        self._cleanup()

    def _handle_message(self, identity, msg):
        """Handle message from client."""
        client_id = msg.get('client_id', -1)
        msg_type = msg.get('type', '')

        if msg_type == 'REGISTER':
            self.clients[identity] = client_id
            self.in_flight[client_id] = 0  # Initialize in-flight counter
            width = msg.get('width', 800)
            height = msg.get('height', 600)
            print(f"[HOST] Client {client_id} registered (identity={identity})")
            self.client_registered.emit(client_id, width, height)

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
        import json
        self.socket.send_multipart([identity, json.dumps(cmd).encode()])

        # Track in-flight commands
        self.total_sent += 1
        client_id = self.clients.get(identity, -1)
        if client_id >= 0:
            self.in_flight[client_id] = self.in_flight.get(client_id, 0) + 1

    def _update_load_shedding(self):
        """Update in-flight stats for debugging (load shedding disabled - handled by render gating)."""
        total_in_flight = sum(self.in_flight.values())

        # Track history for debugging stats
        self._in_flight_history.append(total_in_flight)
        if len(self._in_flight_history) > self._in_flight_history_max:
            self._in_flight_history.pop(0)

    def _log_queue_stats(self):
        """Log queue statistics."""
        total_in_flight = sum(self.in_flight.values())
        per_client = ", ".join(f"c{cid}:{cnt}" for cid, cnt in sorted(self.in_flight.items()))
        print(f"[HOST-Q] sent={self.total_sent} recv={self.total_received} in_flight={total_in_flight} ({per_client})")

    def send_command(self, client_id, cmd):
        """Queue command for client."""
        # Update stats for debugging
        self._update_load_shedding()

        # Find identity for client_id
        identity = None
        for ident, cid in self.clients.items():
            if cid == client_id:
                identity = ident
                break

        if identity:
            self._send_to_client(identity, cmd)
        else:
            # Client not connected yet - queue command
            if client_id not in self.pending_commands:
                self.pending_commands[client_id] = []
            self.pending_commands[client_id].append(cmd)

    def send_to_all(self, cmd):
        """Send command to all connected clients."""
        for identity in self.clients:
            self._send_to_client(identity, cmd)

    def remove_client(self, client_id):
        """Remove a client from tracking (when killed)."""
        # Find and remove from clients dict
        identity_to_remove = None
        for identity, cid in self.clients.items():
            if cid == client_id:
                identity_to_remove = identity
                break
        if identity_to_remove:
            del self.clients[identity_to_remove]
            print(f"[HOST] Removed client {client_id} from ZMQ tracking")
        # Clear pending commands
        if client_id in self.pending_commands:
            del self.pending_commands[client_id]
        # Clear in-flight tracking
        if client_id in self.in_flight:
            del self.in_flight[client_id]

    def stop(self):
        """Stop server."""
        # Send QUIT to all clients
        self.send_to_all({'cmd': 'QUIT'})
        time.sleep(0.5)  # Give clients time to receive
        self.running = False

    def _cleanup(self):
        """Cleanup ZMQ."""
        if self.socket:
            self.socket.close()
        if self.context:
            self.context.term()
        print("[HOST] ZMQ cleaned up")


class ViewportWidget(QLabel):
    """Widget for displaying rendered images from a client."""

    def __init__(self, client_id, parent=None):
        super().__init__(parent)
        self.client_id = client_id

        self.setMinimumSize(300, 225)
        self.setStyleSheet("border: 1px solid gray; background-color: #1a1a1a;")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setScaledContents(True)

        # Camera state
        self.camera_distance = 15.0
        self.camera_azimuth = 0.0
        self.camera_elevation = 30.0
        self.camera_center = [0.0, 0.0, 0.0]  # Pan target (x, y, z)

        # Mouse
        self.last_mouse_pos = None
        self.setMouseTracking(True)

        # Render timing
        self.last_render_ms = 0.0

        # Callback for sending commands
        self.send_command = None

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
        was_pending = self._render_pending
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
            # Previous render not done - schedule retry in 50ms
            if not self._render_pending:
                self._render_pending = True
                self._render_timer.start(50)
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
            self._render_timer.start(50)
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
            self.camera_elevation = np.clip(self.camera_elevation, -89, 89)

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

    def resizeEvent(self, event):
        """Handle resize - debounce and notify client."""
        super().resizeEvent(event)

        new_width = max(50, event.size().width())
        new_height = max(50, event.size().height())

        if new_width != self.render_width or new_height != self.render_height:
            self._pending_width = new_width
            self._pending_height = new_height
            # Debounce: wait 200ms after last resize before sending to client
            self._resize_timer.start(200)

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

    def __init__(self, port=DEFAULT_PORT, num_clients=NUM_CLIENTS,
                 initial_width=506, initial_height=431):
        super().__init__()
        self.setWindowTitle("NDV Display (v3.7)")
        self.setGeometry(50, 50, 1400, 900)

        self.port = port
        self.num_clients = 0  # No clients initially - spawned on Generate
        self.default_num_clients = num_clients  # Default for spinbox
        self.initial_width = initial_width
        self.initial_height = initial_height

        # WSL processes
        self.wsl_processes = []
        try:
            self.wsl_host_ip = get_wsl_host_ip()
            print(f"[HOST] Detected WSL host IP: {self.wsl_host_ip}")
        except RuntimeError as e:
            print(f"[HOST] Error detecting WSL host IP. Assuming mac/linux localhost.")
            self.wsl_host_ip = None

        # Data
        self.xyzsc_list = []
        self.current_idx = 0
        self.loaded_data = None  # Stores loaded Nd data for rebuild
        self.current_data_path = None  # Path to current data file

        # Animation timer
        self.animation_timer = QTimer()
        self.animation_timer.timeout.connect(self._advance_frame)

        # Frame index throttling - max one SET_FRAME_INDEX per 50ms
        self._frame_idx_timer = QTimer()
        self._frame_idx_timer.setSingleShot(True)
        self._frame_idx_timer.timeout.connect(self._on_frame_idx_timer)
        self._frame_idx_pending = False
        self._pending_frame_idx = 0
        self._last_sent_frame_idx = -1  # Track last sent to avoid redundant sends

        # Setup ZMQ host
        self.zmq_thread = ZMQHostThread(port)
        self.zmq_thread.client_registered.connect(self._on_client_registered)
        self.zmq_thread.image_received.connect(self._on_image_received)
        self.zmq_thread.response_received.connect(self._on_response_received)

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

        control_panel = self._create_control_panel()

        main_layout.addWidget(self.grid_widget, 3)
        main_layout.addWidget(control_panel, 1)

        # Start ZMQ server only (no clients yet)
        self.zmq_thread.start()
        print("[HOST] Ready - click Generate to spawn clients")

    def _spawn_wsl_clients(self):
        """Spawn WSL client processes."""
        print(f"[HOST] Spawning {self.num_clients} WSL clients...")

        for i in range(self.num_clients):
            cmd = [
                "wsl",
                "bash",
                f"{WSL_SCRIPT_PATH}/mndv_3.7_cli_starter.sh",
                str(i), str(self.initial_width), str(self.initial_height),
                self.wsl_host_ip,
            ] if self.wsl_host_ip is not None else [
                "bash",
                f"mndv_3.7_cli_starter.sh",
                str(i), str(self.initial_width), str(self.initial_height)
            ]

            print(f"[HOST] Starting client {i}: {' '.join(cmd)}")

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
            )
            self.wsl_processes.append(proc)
            # check for process errors:
            time.sleep(0.5)  # Stagger startups
            if proc.poll() is not None:
                output, _ = proc.communicate(timeout=30)
                print(f"[HOST] Client {i} failed to start. Output:\n{output.decode()}")


        print(f"[HOST] Spawned {len(self.wsl_processes)} processes")

    def _rebuild_clients(self, num_heads):
        """Rebuild clients and viewports for new head count."""
        if num_heads == self.num_clients:
            return  # No change needed

        print(f"[HOST] Rebuilding: {self.num_clients} -> {num_heads} heads")

        # Kill excess clients if shrinking
        while len(self.wsl_processes) > num_heads:
            proc = self.wsl_processes.pop()
            killed_id = len(self.wsl_processes)
            print(f"[HOST] Killing excess client {killed_id}")
            # Send QUIT command before terminating
            self.zmq_thread.send_command(killed_id, {'cmd': 'QUIT'})
            # Remove from ZMQ tracking
            self.zmq_thread.remove_client(killed_id)
            time.sleep(0.2)
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception as e:
                print(f"[HOST] Error terminating client: {e}")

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
            print(f"[HOST] All clients destroyed")
        else:
            grid_cols = math.ceil(math.sqrt(num_heads))
            grid_rows = math.ceil(num_heads / grid_cols)
            print(f"[HOST] Creating {grid_rows}x{grid_cols} viewport grid for {num_heads} heads")

        # Create new viewports
        for i in range(num_heads):
            vp = ViewportWidget(i)
            vp.send_command = self._send_command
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

        for i in range(old_count, num_heads):
            cmd = [
                "wsl",
                "bash",
                f"{WSL_SCRIPT_PATH}/mndv_3.7_cli_starter.sh",
                str(i), str(self.initial_width), str(self.initial_height),
                self.wsl_host_ip,
            ]
            print(f"[HOST] Starting client {i}: {' '.join(cmd)}")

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
                print(f"[HOST] Client {i} failed to start. Output:\n{output.decode()}")

        print(f"[HOST] Now have {len(self.wsl_processes)} clients, {len(self.viewports)} viewports")

    def _send_command(self, client_id, cmd):
        """Send command to specific client."""
        self.zmq_thread.send_command(client_id, cmd)

    def _on_client_registered(self, client_id, width, height):
        """Handle client registration."""
        print(f"[HOST] Client {client_id} ready ({width}x{height})")
        self.status_label.setText(f"Clients: {len(self.zmq_thread.clients)}/{self.num_clients}")

    def _on_image_received(self, client_id, img_bytes, shape, render_ms):
        """Handle received image."""
        if 0 <= client_id < len(self.viewports):
            self.viewports[client_id].set_image(img_bytes, shape, render_ms)
            self.timing_label.setText(f"Client {client_id}: {render_ms:.1f}ms")

    def _on_response_received(self, client_id, response):
        """Handle response from client."""
        # Print notable responses
        if 'frame_count' in response:  # response to LOAD_FRAMES_FILE
            print(f"[HOST] Client {client_id}: loaded {response['frame_count']} frames")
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
                print(f"[HOST] Client {client_id}: Point at ({x},{y}) = index {idx}")
                self.point_label.setText(f"Point: {idx} (client {client_id})")
            else:
                print(f"[HOST] Client {client_id}: No point at ({x},{y})")
                self.point_label.setText(f"Point: -- (client {client_id})")
        elif 'error' in response:
            print(f"[HOST] Client {client_id} error: {response['error']}")

    def _sync_all_settings_to_client(self, client_id):
        """Send all current UI settings to a specific client."""
        # Point size
        actual_size = self.point_size_slider.value() / 15.0
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_POINT_SIZE', 'size': actual_size})

        # Background color
        r = self.red_slider.value() / 100.0
        g = self.green_slider.value() / 100.0
        b = self.blue_slider.value() / 100.0
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_BACKGROUND', 'r': r, 'g': g, 'b': b})

        # Projection mode
        is_perspective = self.perspective_checkbox.isChecked()
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_PROJECTION', 'perspective': is_perspective})

        # Normals settings
        show_normals = self.show_field_checkbox.isChecked()
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_SHOW_NORMALS', 'show': show_normals})

        normal_size = self.field_scale_slider.value() / 100.0
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_NORMAL_SIZE', 'size': normal_size})

        normal_gray = self.field_color_slider.value() / 100.0
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_NORMAL_COLOR', 'gray': normal_gray})

        # Line width
        line_width_factor = 1. if is_perspective else 10.
        line_width = self.field_line_width_slider.value() / 100.0
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_LINE_WIDTH', 'width': line_width * line_width_factor})

        # Rendering settings
        msaa_text = self.msaa_combo.currentText()
        msaa = int(msaa_text.split()[0])
        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_RENDERING',
            'msaa': msaa,
            'antialiasing': self.aa_checkbox.isChecked(),
            'aa_temporal': self.aa_temporal_checkbox.isChecked(),
            'ambient_occlusion': self.ao_checkbox.isChecked(),
            'ao_ssct': self.ao_ssct_checkbox.isChecked(),
            'post_processing': self.postproc_checkbox.isChecked(),
            'shadowing': self.shadow_checkbox.isChecked(),
            'shadow_type': self.shadow_type_combo.currentText()
        })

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

        self.status_label = QLabel(f"Clients: 0/{self.num_clients}")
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
        color_row.addWidget(self.color_mode_combo)
        color_row.addStretch()
        pc_layout.addLayout(color_row)

        # Normalization selector
        norm_row = QHBoxLayout()
        norm_row.addWidget(QLabel("Norm:"))
        self.norm_mode_combo = QComboBox()
        self.norm_mode_combo.addItems(nd_data.get_available_norms())
        self.norm_mode_combo.setCurrentText('none')
        self.norm_mode_combo.currentIndexChanged.connect(self._on_norm_mode_changed)
        norm_row.addWidget(self.norm_mode_combo)
        norm_row.addStretch()
        pc_layout.addLayout(norm_row)

        pc_layout.addWidget(QLabel("Point Size:"))
        self.point_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.point_size_slider.setRange(POINT_SIZE_SLIDER_MIN, POINT_SIZE_SLIDER_MAX)
        self.point_size_slider.setValue(POINT_SIZE_SLIDER_DEFAULT)
        self.point_size_slider.valueChanged.connect(self._on_point_size_changed)
        pc_layout.addWidget(self.point_size_slider)

        self.point_size_label = QLabel(f"{POINT_SIZE_SLIDER_DEFAULT / 20.0:.2f}x")
        pc_layout.addWidget(self.point_size_label)

        tab1_layout.addWidget(pc_group)

        # Normals
        field_group = QGroupBox("Vector Field")
        field_layout = QVBoxLayout()
        field_group.setLayout(field_layout)

        self.show_field_checkbox = QCheckBox("Show Field")
        self.show_field_checkbox.setChecked(False)
        self.show_field_checkbox.stateChanged.connect(self._on_show_field_changed)
        field_layout.addWidget(self.show_field_checkbox)

        field_layout.addWidget(QLabel("Field Scale:"))
        self.field_scale_slider = QSlider(Qt.Orientation.Horizontal)
        self.field_scale_slider.setRange(1, 200)  # 0.01x to 2.0x (value/100)
        self.field_scale_slider.setValue(10)  # 0.1x default
        self.field_scale_slider.valueChanged.connect(self._on_field_scale_changed)
        field_layout.addWidget(self.field_scale_slider)

        self.field_scale_label = QLabel("0.10x")
        field_layout.addWidget(self.field_scale_label)

        field_layout.addWidget(QLabel("Field Color (gray):"))
        self.field_color_slider = QSlider(Qt.Orientation.Horizontal)
        self.field_color_slider.setRange(0, 100)  # 0.0 to 1.0
        self.field_color_slider.setValue(80)  # Light gray default
        self.field_color_slider.valueChanged.connect(self._on_field_color_changed)
        field_layout.addWidget(self.field_color_slider)

        self.field_color_label = QLabel("0.80")
        field_layout.addWidget(self.field_color_label)

        field_layout.addWidget(QLabel("Field Line Width:"))
        self.field_line_width_slider = QSlider(Qt.Orientation.Horizontal)
        self.field_line_width_slider.setRange(5, 500)  # 0.05 to 5.0 (value/100)
        self.field_line_width_slider.setValue(50)  # 0.5 default
        self.field_line_width_slider.valueChanged.connect(self._on_field_line_width_changed)
        field_layout.addWidget(self.field_line_width_slider)

        self.field_line_width_label = QLabel("0.50")
        field_layout.addWidget(self.field_line_width_label)

        tab1_layout.addWidget(field_group)

        # Animation Controls
        anim_group = QGroupBox("Animation")
        anim_layout = QVBoxLayout()
        anim_group.setLayout(anim_layout)

        self.auto_play_checkbox = QCheckBox("Auto Play")
        self.auto_play_checkbox.stateChanged.connect(self._on_auto_play_changed)
        anim_layout.addWidget(self.auto_play_checkbox)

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
        self.perspective_checkbox.setChecked(True)
        self.perspective_checkbox.stateChanged.connect(self._on_perspective_changed)
        camera_layout.addWidget(self.perspective_checkbox)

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
        self.heads_input = QLineEdit(str(self.default_num_clients))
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
        self.n_rot_input = QLineEdit("5")
        self.n_rot_input.setValidator(QIntValidator(1, 100))
        self.n_rot_input.setFixedWidth(30)
        row2.addWidget(self.n_rot_input)
        row2.addWidget(QLabel("Steps:"))
        self.n_steps_input = QLineEdit("60")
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
        """Request frame index change (throttled - max one per 50ms)."""
        self._pending_frame_idx = idx
        if not self._frame_idx_pending:
            # No pending send - send immediately
            self._do_send_frame_idx()
        # If already pending, timer will pick up the latest index when it fires

    def _do_send_frame_idx(self):
        """Actually send frame index to all clients."""
        self.zmq_thread.send_to_all({'cmd': 'SET_FRAME_INDEX', 'index': self._pending_frame_idx})
        self._last_sent_frame_idx = self._pending_frame_idx
        # Mark pending and schedule timer - if new requests come before timer fires,
        # they just update _pending_frame_idx; timer will send the latest
        self._frame_idx_pending = True
        self._frame_idx_timer.start(50)

    def _on_frame_idx_timer(self):
        """Timer callback - send if pending value changed."""
        self._frame_idx_pending = False
        if self._pending_frame_idx != self._last_sent_frame_idx:
            self._do_send_frame_idx()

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

    def _on_point_size_changed(self, value):
        """Handle point size change."""
        multiplier = value / 20.0
        self.point_size_label.setText(f"{multiplier:.2f}x")
        # Divide by 15 for offscreen rendering scale
        actual_size = value / 15.0
        self.zmq_thread.send_to_all({'cmd': 'SET_POINT_SIZE', 'size': actual_size})
        self._render_all()

    def _on_background_changed(self):
        """Handle background change."""
        r = self.red_slider.value() / 100.0
        g = self.green_slider.value() / 100.0
        b = self.blue_slider.value() / 100.0
        self.zmq_thread.send_to_all({'cmd': 'SET_BACKGROUND', 'r': r, 'g': g, 'b': b})
        self._render_all()

    def _on_perspective_changed(self, state):
        """Handle perspective toggle."""
        is_perspective = (state == Qt.CheckState.Checked.value)
        self.zmq_thread.send_to_all({'cmd': 'SET_PROJECTION', 'perspective': is_perspective})
        self._render_all()

    def _on_show_field_changed(self, state):
        """Handle show normals checkbox."""
        show = (state == Qt.CheckState.Checked.value)
        self.zmq_thread.send_to_all({'cmd': 'SET_SHOW_NORMALS', 'show': show})
        self._render_all()

    def _on_field_scale_changed(self, value):
        """Handle normal size slider change."""
        # Slider range 1-200 maps to 0.01x-2.0x
        size = value / 100.0
        self.field_scale_label.setText(f"{size:.2f}x")
        self.zmq_thread.send_to_all({'cmd': 'SET_NORMAL_SIZE', 'size': size})
        self._render_all()

    def _on_field_color_changed(self, value):
        """Handle normal color slider change."""
        # Slider range 0-100 maps to 0.0-1.0 grayscale
        gray = value / 100.0
        self.field_color_label.setText(f"{gray:.2f}")
        self.zmq_thread.send_to_all({'cmd': 'SET_NORMAL_COLOR', 'gray': gray})
        self._render_all()

    def _on_field_line_width_changed(self, value):
        """Handle line width slider change."""
        # Slider range 5-500 maps to 0.05-5.0
        is_perspective = self.perspective_checkbox.isChecked()
        line_width_factor = 1. if is_perspective else 10.
        width = value / 100.0
        self.field_line_width_label.setText(f"{width:.2f}")
        self.zmq_thread.send_to_all({'cmd': 'SET_LINE_WIDTH', 'width': width * line_width_factor})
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

        # Get MSAA value from combo
        msaa_text = self.msaa_combo.currentText()
        msaa = int(msaa_text.split()[0])  # "1 (Off)" -> 1, "2" -> 2, etc.

        # Send all rendering settings to clients
        self.zmq_thread.send_to_all({
            'cmd': 'SET_RENDERING',
            'msaa': msaa,
            'antialiasing': aa_enabled,
            'aa_temporal': self.aa_temporal_checkbox.isChecked(),
            'ambient_occlusion': ao_enabled,
            'ao_ssct': self.ao_ssct_checkbox.isChecked(),
            'post_processing': self.postproc_checkbox.isChecked(),
            'shadowing': shadow_enabled,
            'shadow_type': self.shadow_type_combo.currentText()
        })
        self._render_all()

    def _on_auto_play_changed(self, state):
        """Handle auto-play toggle."""
        if state == Qt.CheckState.Checked.value:
            fps = self.fps_slider.value()
            interval = int(1000 / fps)
            self.animation_timer.start(interval)
        else:
            self.animation_timer.stop()

    def _on_fps_changed(self, value):
        """Handle FPS slider change."""
        self.fps_label.setText(f"{value} FPS")
        if self.auto_play_checkbox.isChecked():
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
        default_distance = 15.0
        default_azimuth = 0.0
        default_elevation = 30.0
        default_center = [0.0, 0.0, 0.0]

        for vp in self.viewports:
            vp.camera_distance = default_distance
            vp.camera_azimuth = default_azimuth
            vp.camera_elevation = default_elevation
            vp.camera_center = default_center.copy()

        self.zmq_thread.send_to_all({
            'cmd': 'SET_CAMERA',
            'distance': default_distance,
            'azimuth': default_azimuth,
            'elevation': default_elevation,
            'center': default_center
        })
        self._render_all()

    def _generate_test_data(self):
        """Generate test data: save to file with dialog, then load it."""
        # Get parameters from UI
        num_heads = int(self.heads_input.text() or "1")

        if num_heads == 0:
            self._rebuild_clients(0)
            self.xyzsc_list = []
            self.loaded_data = None
            self.current_data_path = None
            self.array_slider.setRange(0, 0)
            self.array_slider.setValue(0)
            print(f"[HOST] All clients destroyed, no data generated")
            return

        # Save data with dialog
        file_path = self._on_save_data()
        if not file_path:
            return  # User cancelled

        # Load the saved file
        self._load_data_file(file_path)

    def _on_save_data(self):
        """Save generated Nd point cloud data to a pickle file.

        Returns:
            File path if saved, None if cancelled
        """
        # Get parameters from UI
        num_heads = int(self.heads_input.text() or "1")
        n = int(self.points_input.text() or "1000")
        d = int(self.dims_input.text() or "10")

        if num_heads == 0:
            print("[HOST] Cannot save data with 0 heads")
            return None

        # Get save file path
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Nd Point Cloud Data", "",
            "Pickle Files (*.pkl);;All Files (*)"
        )
        if not file_path:
            return None  # User cancelled

        # Generate and save Nd data (with all color modes pre-computed)
        data = nd_data.create_nd_data(num_heads, n, d, base_seed=42)
        nd_data.save_nd_data(file_path, data)

        print(f"[HOST] Saved Nd data to {file_path}: {num_heads} heads, {n} samples, {d} dims")
        return file_path

    def _on_load_data(self):
        """Load Nd point cloud data from a file dialog."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Nd Point Cloud Data", "",
            "Pickle Files (*.pkl);;All Files (*)"
        )
        if file_path:
            self._load_data_file(file_path)

    def _load_data_file(self, file_path):
        """Load Nd data from file and project to 3D frames.

        Args:
            file_path: Path to Nd data pickle file
        """
        import os

        # Load and validate data
        try:
            data = nd_data.load_nd_data(file_path)
        except ValueError as e:
            print(f"[HOST] Error: {e}")
            return

        num_heads = data['n_heads']
        n_samples = data['n_samples']
        n_dims = data['n_dims']

        print(f"[HOST] Loading {file_path}: {num_heads} heads, {n_samples} samples, {n_dims} dims")

        # Store data for rebuild
        self.loaded_data = data
        self.current_data_path = file_path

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

        self._build_frames()

        # Wait for clients to connect
        if len(self.zmq_thread.clients) < num_heads:
            print(f"[HOST] Waiting for {num_heads} clients to connect...")
            for i in range(6000):  # Wait up to 10 minutes
                QApplication.processEvents()
                time.sleep(0.1)
                if len(self.zmq_thread.clients) >= num_heads:
                    break
                if i % 100 == 99:
                    print(f"[HOST] Still waiting... {len(self.zmq_thread.clients)}/{num_heads} clients connected")
            print(f"[HOST] {len(self.zmq_thread.clients)} clients connected")

        # Project and send frames
        self._load_norm_frames()

    def _build_frames(self):
        """Rebuild ALL norm projections from loaded data with current color settings.

        Generates one projection file per (head, norm_mode) combination.
        Then loads the currently selected norm mode.
        """
        import os

        if self.loaded_data is None:
            print("[HOST] No data loaded, cannot rebuild frames")
            return

        data = self.loaded_data
        num_heads = data['n_heads']
        n_dims = data['n_dims']
        heads = data['heads']
        colors_dict = data.get('colors', {})

        # Get parameters from UI
        n_rot = int(self.n_rot_input.text() or "5")
        n_steps = int(self.n_steps_input.text() or "60")
        num_frames = n_rot * n_steps

        all_norms = nd_data.get_available_norms()
        print(f"[HOST] Building frames for all norms: {num_heads} heads, norms={all_norms}")

        script_dir = os.path.dirname(os.path.abspath(__file__))
        temp_dir = os.path.join(script_dir, 'temp')
        os.makedirs(temp_dir, exist_ok=True)

        for head_idx, head_data in enumerate(heads):
            print(f"[HOST] Processing head {head_idx}...")

            x_nd = head_data['points']
            normals_nd = head_data['normals']

            # Generate projection for each norm type
            for norm_mode in all_norms:
                dfn = pl.Path(self.current_data_path).stem
                token = self.loaded_data.get('token', 0)
                filename = nd_data.get_frame_filename(dfn, token, head_idx, norm_mode)
                pickle_path = os.path.join(temp_dir, filename)
                relative_path = f'temp/{filename}'
                if pl.Path(pickle_path).is_file():
                    print(f"[HOST] Skipping existing file for head {head_idx}"
                          f" norm={norm_mode}: {relative_path}")
                    continue  # Skip existing

                # Normalize Nd data BEFORE projection (points get offset+scale, normals get scale only)
                x_nd_norm, normals_nd_norm = nd_data.normalize_nd_data(x_nd, normals_nd, norm_mode)

                # Project normalized Nd -> 3D frames
                print(f"[HOST] Projecting head {head_idx} with norm={norm_mode}...")
                frames = nd_data.project_to_frames(x_nd_norm, normals_nd_norm, n_rot, n_steps,
                                                   colors_dict)

                # Write to norm-specific pickle file



                nd_data.save_frames(pickle_path, frames)
                print(f"[HOST] Saved {relative_path}")

        # Update UI
        self.xyzsc_list = list(range(num_frames))
        self.array_slider.setRange(0, num_frames - 1)
        self.array_slider.setValue(0)

        # Load currently selected norm
        print(f"[HOST] Generated {len(all_norms)} projections × {num_heads} heads = {len(all_norms) * num_heads} files")

    def _load_norm_frames(self):
        """Tell clients to load frames for the currently selected norm mode."""
        if self.loaded_data is None:
            return

        num_heads = self.loaded_data['n_heads']
        norm_mode = self.norm_mode_combo.currentText()

        print(f"[HOST] Loading norm={norm_mode} for {num_heads} heads")

        dfn = pl.Path(self.current_data_path).stem
        for head_idx in range(num_heads):
            token = self.loaded_data.get('token', 0)
            filename = nd_data.get_frame_filename(dfn, token, head_idx, norm_mode)
            relative_path = f'temp/{filename}'
            self.zmq_thread.send_command(head_idx, {'cmd': 'LOAD_FRAMES_FILE', 'path': relative_path})

        # Force render after loading (callback also renders but this ensures it)
        self._render_all()

    def _on_color_mode_changed(self):
        """Handle color mode change - rebuild all projections."""
        color_mode = self.color_mode_combo.currentText()
        self.zmq_thread.send_to_all({'cmd': 'SET_COLOR_MODE',
                                     'color_mode': color_mode})
        self._render_all()

    def _on_norm_mode_changed(self):
        """Handle normalization mode change - just load different files."""
        if self.loaded_data is not None:
            self._load_norm_frames()

    def _hsv_to_rgb_array(self, hue, n):
        """Generate Nx3 RGB colors with given hue and random saturation/value."""
        # Random saturation (0.5-1.0) and value (0.6-1.0) for variety
        s = np.random.rand(n) * 0.5 + 0.5
        v = np.random.rand(n) * 0.4 + 0.6

        # HSV to RGB conversion
        h = np.full(n, hue * 6)  # hue in [0, 6)
        i = h.astype(int) % 6
        f = h - i
        p = v * (1 - s)
        q = v * (1 - f * s)
        t = v * (1 - (1 - f) * s)

        rgb = np.zeros((n, 3), dtype=np.float32)
        mask0 = (i == 0)
        mask1 = (i == 1)
        mask2 = (i == 2)
        mask3 = (i == 3)
        mask4 = (i == 4)
        mask5 = (i == 5)

        rgb[mask0] = np.stack([v[mask0], t[mask0], p[mask0]], axis=1)
        rgb[mask1] = np.stack([q[mask1], v[mask1], p[mask1]], axis=1)
        rgb[mask2] = np.stack([p[mask2], v[mask2], t[mask2]], axis=1)
        rgb[mask3] = np.stack([p[mask3], q[mask3], v[mask3]], axis=1)
        rgb[mask4] = np.stack([t[mask4], p[mask4], v[mask4]], axis=1)
        rgb[mask5] = np.stack([v[mask5], p[mask5], q[mask5]], axis=1)

        return rgb

    def _render_all(self):
        """Request render from all clients."""
        for vp in self.viewports:
            vp.request_render()

    def closeEvent(self, event):
        """Handle close - shutdown clients."""
        print("[HOST] Closing - shutting down clients...")

        for i, proc in enumerate(self.wsl_processes):
            if proc.poll() is not None:
                output, _ = proc.communicate(timeout=30)
                print(f"[HOST] Client {i} output:\n{output.decode()}")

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

        print("[HOST] All clients terminated")
        event.accept()


def main():
    import argparse

    parser = argparse.ArgumentParser(description='NDV Display Host')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='ZMQ port')
    parser.add_argument('--clients', type=int, default=NUM_CLIENTS, help='Number of clients')
    parser.add_argument('--width', type=int, default=506, help='Initial render width')
    parser.add_argument('--height', type=int, default=431, help='Initial render height')
    args = parser.parse_args()

    print("=" * 60)
    print("NDV Display Host v3.7")
    print("=" * 60)
    print(f"Port: {args.port}")
    print(f"Clients: {args.clients}")
    print()

    app = QApplication(sys.argv)
    window = MainWindow(
        port=args.port,
        num_clients=args.clients,
        initial_width=args.width,
        initial_height=args.height
    )
    window.show()

    print("[HOST] Window shown")
    print("- Generate Test Data: Create point cloud")
    print("- Mouse drag/wheel in viewports: Camera control")
    print("- Close window: Terminates all clients")

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
