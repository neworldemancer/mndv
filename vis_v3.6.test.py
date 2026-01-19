"""
Test: Open3D OffscreenRenderer + Open3DScene API for point cloud visualization.

This is a standalone test to verify the new rendering approach works
before integrating into the full 2x2 grid visualizer.

Based on expert recommendation to use rendering.OffscreenRenderer instead
of visualization.Visualizer for multiple independent viewports.

v3.6.test - Qt GUI version
"""

import os
import time
import sys
import numpy as np
import open3d as o3d
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QLabel, QPushButton
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap, QImage
import open3d.visualization.gui as gui

N_POINTS = 10_000


def create_test_pointcloud():
    """Create a simple test point cloud."""
    xyz = np.random.rand(N_POINTS, 3) * 10 - 5  # Center around origin
    colors = np.random.rand(N_POINTS, 3)  # Random RGB colors

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    cloud.colors = o3d.utility.Vector3dVector(colors)
    return cloud


class OffscreenRenderWidget(QLabel):
    """Widget using Open3D OffscreenRenderer + Open3DScene API."""

    def __init__(self, width=800, height=600, parent=None):
        super().__init__(parent)
        self.render_width = width
        self.render_height = height

        self.setMinimumSize(400, 300)
        self.setStyleSheet("border: 1px solid gray; background-color: #1a1a1a;")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setScaledContents(True)

        # Open3D rendering objects
        self.renderer = None
        self.scene = None
        self.cloud = None
        self.material = None

        # Camera state
        self.camera_distance = 15.0
        self.camera_azimuth = 0.0
        self.camera_elevation = 30.0

        # Mouse interaction
        self.last_mouse_pos = None
        self.setMouseTracking(True)

        self._initialize_renderer()

    def _initialize_renderer(self):
        """Initialize OffscreenRenderer and Open3DScene."""
        try:
            print("[TEST] Initializing renderer...")

            # Try to initialize GUI application first (may be needed for rendering)
            resource_path = os.path.join(os.path.dirname(o3d.__file__), "resources")
            print(f"[TEST] Resource path: {resource_path}")

            print(f"[TEST] Creating OffscreenRenderer {self.render_width}x{self.render_height}...")
            self.renderer = o3d.visualization.rendering.OffscreenRenderer(
                self.render_width, self.render_height
            )
            print(f"[TEST] OffscreenRenderer created: {self.render_width}x{self.render_height}")

            print("[TEST] Getting scene...")
            self.scene = self.renderer.scene
            print(f"[TEST] Scene obtained: {self.scene}")

            # Set background color
            self.scene.set_background([0.1, 0.1, 0.1, 1.0])
            print("[TEST] Background set")

            # Create material for point cloud
            self.material = o3d.visualization.rendering.MaterialRecord()
            self.material.shader = "defaultUnlit"
            self.material.point_size = 5.0
            print("[TEST] Material created")

            print("[TEST] Renderer initialized successfully!")

        except Exception as e:
            print(f"[TEST] FAIL: {e}")
            import traceback
            traceback.print_exc()

    def set_pointcloud(self, cloud):
        """Set the point cloud to render."""
        if self.scene is None:
            print("[TEST] Scene not initialized!")
            return

        try:
            # Remove old geometry if exists
            if self.cloud is not None:
                self.scene.remove_geometry("cloud")
                print("[TEST] Old geometry removed")

            self.cloud = cloud

            # Add geometry to scene
            self.scene.add_geometry("cloud", self.cloud, self.material)
            print(f"[TEST] Geometry added: {len(cloud.points)} points")

            # Setup camera to view the point cloud
            bbox = self.cloud.get_axis_aligned_bounding_box()
            center = bbox.get_center()
            print(f"[TEST] BBox center: {center}")

            self._update_camera()
            self.render_and_display()

        except Exception as e:
            print(f"[TEST] set_pointcloud error: {e}")
            import traceback
            traceback.print_exc()

    def _update_camera(self):
        """Update camera position based on azimuth/elevation."""
        if self.scene is None or self.cloud is None:
            return

        try:
            bbox = self.cloud.get_axis_aligned_bounding_box()
            center = bbox.get_center()

            azimuth_rad = np.radians(self.camera_azimuth)
            elevation_rad = np.radians(self.camera_elevation)

            x = self.camera_distance * np.cos(elevation_rad) * np.sin(azimuth_rad)
            y = self.camera_distance * np.sin(elevation_rad)
            z = self.camera_distance * np.cos(elevation_rad) * np.cos(azimuth_rad)

            eye = center + np.array([x, y, z])
            up = [0, 1, 0]

            self.scene.camera.look_at(center, eye, up)

        except Exception as e:
            print(f"[TEST] _update_camera error: {e}")

    def render_and_display(self):
        """Render the scene and display in the widget."""
        if self.renderer is None:
            return

        try:
            img = self.renderer.render_to_image()
            img_array = np.asarray(img)
            print(f"[TEST] Rendered: shape={img_array.shape}, dtype={img_array.dtype}, "
                  f"min={img_array.min()}, max={img_array.max()}")

            height, width = img_array.shape[:2]
            if len(img_array.shape) == 3:
                if img_array.shape[2] == 3:
                    bytes_per_line = width * 3
                    q_image = QImage(img_array.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
                elif img_array.shape[2] == 4:
                    bytes_per_line = width * 4
                    q_image = QImage(img_array.data, width, height, bytes_per_line, QImage.Format.Format_RGBA8888)
                else:
                    print(f"[TEST] Unexpected channels: {img_array.shape[2]}")
                    return
            else:
                print(f"[TEST] Unexpected image shape: {img_array.shape}")
                return

            pixmap = QPixmap.fromImage(q_image)
            self.setPixmap(pixmap)

        except Exception as e:
            print(f"[TEST] render_and_display error: {e}")
            import traceback
            traceback.print_exc()

    def save_frame(self, filepath="frame.png"):
        """Render and save frame to file."""
        if self.renderer is None:
            print("[TEST] save_frame: Renderer not initialized!")
            return False

        try:
            print(f"[TEST] Rendering frame...")
            img = self.renderer.render_to_image()

            img_array = np.asarray(img)
            print(f"[TEST] Frame: shape={img_array.shape}, dtype={img_array.dtype}, "
                  f"min={img_array.min()}, max={img_array.max()}")

            print(f"[TEST] Saving to {filepath}...")
            o3d.io.write_image(filepath, img)
            print(f"[TEST] Saved successfully: {filepath}")
            return True

        except Exception as e:
            print(f"[TEST] save_frame error: {e}")
            import traceback
            traceback.print_exc()
            return False

    def mousePressEvent(self, event):
        self.last_mouse_pos = (event.position().x(), event.position().y())

    def mouseMoveEvent(self, event):
        if self.last_mouse_pos is None:
            self.last_mouse_pos = (event.position().x(), event.position().y())
            return

        if event.buttons() & Qt.MouseButton.LeftButton:
            dx = event.position().x() - self.last_mouse_pos[0]
            dy = event.position().y() - self.last_mouse_pos[1]

            self.camera_azimuth += dx * 0.5
            self.camera_elevation += dy * 0.5
            self.camera_elevation = np.clip(self.camera_elevation, -89, 89)

            self._update_camera()
            self.render_and_display()

        self.last_mouse_pos = (event.position().x(), event.position().y())

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta > 0:
            self.camera_distance *= 0.9
        else:
            self.camera_distance *= 1.1
        self.camera_distance = np.clip(self.camera_distance, 1.0, 100.0)

        self._update_camera()
        self.render_and_display()

    def resizeEvent(self, event):
        super().resizeEvent(event)

        new_width = max(100, event.size().width())
        new_height = max(100, event.size().height())

        if new_width != self.render_width or new_height != self.render_height:
            print(f"[TEST] Resize: {self.render_width}x{self.render_height} -> {new_width}x{new_height}")
            self.render_width = new_width
            self.render_height = new_height

            old_cloud = self.cloud
            self._initialize_renderer()

            if old_cloud is not None:
                self.set_pointcloud(old_cloud)


class TestWindow(QMainWindow):
    """Test window with single OffscreenRenderer viewport."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Open3D OffscreenRenderer Test (v3.6)")
        self.setGeometry(100, 100, 900, 700)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout()
        central.setLayout(layout)

        self.render_widget = OffscreenRenderWidget()
        layout.addWidget(self.render_widget)

        btn = QPushButton("Generate Test Point Cloud")
        btn.clicked.connect(self.generate_test_data)
        layout.addWidget(btn)

        save_btn = QPushButton("Save Frame to frame.png")
        save_btn.clicked.connect(self.save_frame)
        layout.addWidget(save_btn)

    def save_frame(self):
        self.render_widget.save_frame("frame.png")

    def generate_test_data(self):
        print("\n[TEST] Generating test point cloud...")
        cloud = create_test_pointcloud()
        print(f"[TEST] Created cloud with {len(cloud.points)} points")
        self.render_widget.set_pointcloud(cloud)


def main():
    print("=" * 60)
    print("Open3D OffscreenRenderer Test v3.6 (Qt GUI)")
    print("=" * 60)
    print(f"Open3D version: {o3d.__version__}")
    print()

    has_rendering = hasattr(o3d.visualization, 'rendering')
    print(f"[CHECK] Has o3d.visualization.rendering: {has_rendering}")

    if not has_rendering:
        print("[FAIL] rendering module not available!")
        print("\nAvailable in o3d.visualization:")
        for attr in dir(o3d.visualization):
            if not attr.startswith('_'):
                print(f"  - {attr}")
        return

    print()

    app = QApplication(sys.argv)
    window = TestWindow()
    window.show()

    print("\n[TEST] Window shown. Click 'Generate Test Point Cloud' to test.")
    print("Controls:")
    print("- Left-drag: Rotate camera")
    print("- Wheel: Zoom")
    print("- 'Save Frame': Save current view to frame.png")

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
