"""
Qt ZMQ Host for Open3D Render Clients.

Acts as ZMQ ROUTER server on port 5555.
Spawns WSL client processes and manages 2x2 viewport grid.

v3.6.test_qt_zmq - Host mode (spawns and manages clients)
"""

import sys
import time
import subprocess
import numpy as np
import zmq
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QGridLayout, QLabel, QPushButton,
                             QSlider, QGroupBox)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage

# Config
DEFAULT_PORT = 5555
NUM_CLIENTS = 4
N_POINTS = 50_000
WSL_SCRIPT_PATH = "/mnt/d/development/Transformer_MSU_scripts"

# Slider constants
DEFAULT_BACKGROUND = np.array([0.1, 0.1, 0.1])
POINT_SIZE_SLIDER_MIN = 1
POINT_SIZE_SLIDER_MAX = 100
POINT_SIZE_SLIDER_DEFAULT = 20


class ZMQHostThread(QThread):
    """Thread for ZMQ ROUTER server."""

    client_registered = pyqtSignal(int, int, int)  # client_id, width, height
    image_received = pyqtSignal(int, bytes, tuple, float)  # client_id, data, shape, render_ms
    response_received = pyqtSignal(int, dict)  # client_id, response

    def __init__(self, port=DEFAULT_PORT):
        super().__init__()
        self.port = port
        self.running = False
        self.context = None
        self.socket = None
        self.clients = {}  # identity -> client_id
        self.pending_commands = {}  # client_id -> list of commands

    def run(self):
        """Run ZMQ server loop."""
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.ROUTER)
        self.socket.bind(f"tcp://*:{self.port}")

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
            # Response from client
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

    def send_command(self, client_id, cmd):
        """Queue command for client."""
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

        # Render throttling - max one render per 50ms
        self._render_timer = QTimer()
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._do_render)
        self._render_pending = False
        self._last_render_time = 0.0  # time.perf_counter() of last render

    def set_image(self, img_bytes, shape, render_ms):
        """Set image from bytes."""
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
        """Request render from client (throttled to max 50ms interval)."""
        if immediate:
            self._do_render()
            return

        now = time.perf_counter()
        elapsed_ms = (now - self._last_render_time) * 1000

        if elapsed_ms >= 50:
            # Enough time passed, render immediately
            self._do_render()
        elif not self._render_pending:
            # Schedule render for when 50ms will have passed
            remaining_ms = int(50 - elapsed_ms)
            self._render_pending = True
            self._render_timer.start(max(1, remaining_ms))

    def _do_render(self):
        """Actually send render request."""
        self._render_pending = False
        self._last_render_time = time.perf_counter()
        if self.send_command:
            self.send_command(self.client_id, {'cmd': 'RENDER'})

    def mousePressEvent(self, event):
        self.last_mouse_pos = (event.position().x(), event.position().y())

    def mouseMoveEvent(self, event):
        if self.last_mouse_pos is None:
            self.last_mouse_pos = (event.position().x(), event.position().y())
            return

        if event.buttons() & Qt.MouseButton.LeftButton:
            dx = event.position().x() - self.last_mouse_pos[0]
            dy = event.position().y() - self.last_mouse_pos[1]

            self.camera_azimuth -= dx * 0.5
            self.camera_elevation += dy * 0.5
            self.camera_elevation = np.clip(self.camera_elevation, -89, 89)

            if self.send_command:
                self.send_command(self.client_id, {
                    'cmd': 'SET_CAMERA',
                    'azimuth': self.camera_azimuth,
                    'elevation': self.camera_elevation
                })
                self.request_render()

        self.last_mouse_pos = (event.position().x(), event.position().y())

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta > 0:
            self.camera_distance *= 0.9
        else:
            self.camera_distance *= 1.1
        self.camera_distance = np.clip(self.camera_distance, 1.0, 100.0)

        if self.send_command:
            self.send_command(self.client_id, {
                'cmd': 'SET_CAMERA',
                'distance': self.camera_distance
            })
            self.request_render()

    def resizeEvent(self, event):
        """Handle resize - debounce and notify client."""
        super().resizeEvent(event)

        new_width = max(100, event.size().width())
        new_height = max(100, event.size().height())

        if new_width != self.render_width or new_height != self.render_height:
            self._pending_width = new_width
            self._pending_height = new_height
            # Debounce: wait 200ms after last resize before sending to client
            self._resize_timer.start(200)

    def _do_resize(self):
        """Actually send resize command after debounce delay."""
        if self._pending_width != self.render_width or self._pending_height != self.render_height:
            old_width, old_height = self.render_width, self.render_height
            self.render_width = self._pending_width
            self.render_height = self._pending_height

            print(f"[VP{self.client_id}] Resize: {old_width}x{old_height} -> {self.render_width}x{self.render_height}")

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
        self.setWindowTitle("Open3D ZMQ Host (v3.6.test_qt_zmq)")
        self.setGeometry(100, 100, 1400, 900)

        self.port = port
        self.num_clients = num_clients
        self.initial_width = initial_width
        self.initial_height = initial_height

        # WSL processes
        self.wsl_processes = []

        # Data
        self.xyzsc_list = []
        self.current_idx = 0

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

        # Viewport grid
        grid_widget = QWidget()
        grid_layout = QGridLayout()
        grid_layout.setSpacing(2)
        grid_widget.setLayout(grid_layout)

        self.viewports = []
        for i in range(num_clients):
            vp = ViewportWidget(i)
            vp.send_command = self._send_command
            self.viewports.append(vp)
            row, col = i // 2, i % 2
            grid_layout.addWidget(vp, row, col)

        grid_layout.setRowStretch(0, 1)
        grid_layout.setRowStretch(1, 1)
        grid_layout.setColumnStretch(0, 1)
        grid_layout.setColumnStretch(1, 1)

        control_panel = self._create_control_panel()

        main_layout.addWidget(grid_widget, 3)
        main_layout.addWidget(control_panel, 1)

        # Start ZMQ and spawn clients
        self.zmq_thread.start()
        time.sleep(1.0)
        self._spawn_wsl_clients()

    def _spawn_wsl_clients(self):
        """Spawn WSL client processes."""
        print(f"[HOST] Spawning {self.num_clients} WSL clients...")

        for i in range(self.num_clients):
            cmd = [
                "wsl",
                "bash",
                f"{WSL_SCRIPT_PATH}/run_wsl_vis_clients_v3.6.test.sh",
                str(i), str(self.initial_width), str(self.initial_height),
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
        if 'frame_count' in response:
            print(f"[HOST] Client {client_id}: loaded {response['frame_count']} frames")
        elif 'error' in response:
            print(f"[HOST] Client {client_id} error: {response['error']}")

    def _create_control_panel(self):
        """Create control panel."""
        panel = QWidget()
        panel.setMaximumWidth(350)
        layout = QVBoxLayout()
        panel.setLayout(layout)

        title = QLabel("ZMQ Host (v3.6)")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-weight: bold; font-size: 16px; padding: 10px;")
        layout.addWidget(title)

        # Status
        status_group = QGroupBox("Status")
        status_layout = QVBoxLayout()
        status_group.setLayout(status_layout)

        self.status_label = QLabel(f"Clients: 0/{self.num_clients}")
        status_layout.addWidget(self.status_label)

        self.timing_label = QLabel("Render: -- ms")
        status_layout.addWidget(self.timing_label)

        layout.addWidget(status_group)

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

        layout.addWidget(array_group)

        # Point Cloud Controls
        pc_group = QGroupBox("Point Cloud")
        pc_layout = QVBoxLayout()
        pc_group.setLayout(pc_layout)

        pc_layout.addWidget(QLabel("Point Size:"))
        self.point_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.point_size_slider.setRange(POINT_SIZE_SLIDER_MIN, POINT_SIZE_SLIDER_MAX)
        self.point_size_slider.setValue(POINT_SIZE_SLIDER_DEFAULT)
        self.point_size_slider.valueChanged.connect(self._on_point_size_changed)
        pc_layout.addWidget(self.point_size_slider)

        layout.addWidget(pc_group)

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

        layout.addWidget(bg_group)

        # Actions
        actions_group = QGroupBox("Actions")
        actions_layout = QVBoxLayout()
        actions_group.setLayout(actions_layout)

        gen_btn = QPushButton("Generate Test Data")
        gen_btn.clicked.connect(self._generate_test_data)
        actions_layout.addWidget(gen_btn)

        render_btn = QPushButton("Render All")
        render_btn.clicked.connect(self._render_all)
        actions_layout.addWidget(render_btn)

        layout.addWidget(actions_group)
        layout.addStretch()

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

    def _on_array_changed(self, value):
        """Handle array change - send just index to all clients."""
        if not self.xyzsc_list:
            return

        self.current_idx = value

        # Just send the frame index - data already loaded
        self.zmq_thread.send_to_all({'cmd': 'SET_FRAME_INDEX', 'index': value})

        self.array_label.setText(f"Array: {value}/{len(self.xyzsc_list)-1}")

        # Request renders
        self._render_all()

    def _on_point_size_changed(self, value):
        """Handle point size change."""
        self.zmq_thread.send_to_all({'cmd': 'SET_POINT_SIZE', 'size': float(value)})
        self._render_all()

    def _on_background_changed(self):
        """Handle background change."""
        r = self.red_slider.value() / 100.0
        g = self.green_slider.value() / 100.0
        b = self.blue_slider.value() / 100.0
        self.zmq_thread.send_to_all({'cmd': 'SET_BACKGROUND', 'r': r, 'g': g, 'b': b})
        self._render_all()

    def _generate_test_data(self):
        """Generate test data and save to pickle file for clients to load."""
        import pickle
        import os

        print("[HOST] Generating test data...")

        n = N_POINTS
        xyz = np.random.rand(n, 3) * 10 - 5
        s = np.random.rand(n, 1) * 0.5 + 0.1
        c = np.random.randint(0, 0xFFFFFF, size=(n, 1))

        self.xyzsc_list = []
        n_r = 5
        for phi in np.linspace(0, 2*np.pi*n_r, 60*n_r):
            rot = np.array([[np.cos(phi), -np.sin(phi), 0],
                            [np.sin(phi),  np.cos(phi), 0],
                            [0,            0,           1]])
            xyz_rot = xyz @ rot.T
            arr = np.hstack((xyz_rot, s, c))
            self.xyzsc_list.append(arr)

        print(f"[HOST] Generated {len(self.xyzsc_list)} arrays with {n} points")

        # Prepare frames as list of (xyz, colors) tuples
        frames = []
        for arr in self.xyzsc_list:
            xyz_frame = arr[:, :3].astype(np.float64)
            colors = self._unpack_colors(arr[:, 4])
            frames.append((xyz_frame, colors))

        # Write to temp pickle file (use relative path for cross-platform)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        temp_dir = os.path.join(script_dir, 'temp')
        os.makedirs(temp_dir, exist_ok=True)
        pickle_path = os.path.join(temp_dir, 'frames.pkl')
        relative_path = 'temp/frames.pkl'

        print(f"[HOST] Writing {len(frames)} frames to {pickle_path}...")
        with open(pickle_path, 'wb') as f:
            pickle.dump(frames, f)
        print(f"[HOST] Pickle file written")

        print(f"[HOST] Asking clients to load: {relative_path}")
        self.zmq_thread.send_to_all({'cmd': 'LOAD_FRAMES_FILE', 'path': relative_path})

        self.array_slider.setRange(0, len(self.xyzsc_list) - 1)
        self.array_slider.setValue(0)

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

    parser = argparse.ArgumentParser(description='Open3D ZMQ Qt Host')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='ZMQ port')
    parser.add_argument('--clients', type=int, default=NUM_CLIENTS, help='Number of clients')
    parser.add_argument('--width', type=int, default=506, help='Initial render width')
    parser.add_argument('--height', type=int, default=431, help='Initial render height')
    args = parser.parse_args()

    print("=" * 60)
    print("Open3D ZMQ Qt Host v3.6.test_qt_zmq")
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
