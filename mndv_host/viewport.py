"""ViewportWidget: displays one render head and forwards mouse camera control."""


import numpy as np
from PyQt6.QtWidgets import (QLabel)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage



# Import centralized constants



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
