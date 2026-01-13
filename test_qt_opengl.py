"""Minimal Qt GUI with embedded Open3D visualization using Qt image display."""

import sys
import numpy as np
import open3d as o3d
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton, QSlider,
                             QGroupBox, QSpinBox, QDoubleSpinBox)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtWidgets import QLabel as QImageLabel


class Open3DWidget(QImageLabel):
    """Widget for Open3D visualization using Qt image display instead of OpenGL."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.vis = None
        self.geometry_added = False
        self.point_cloud = None
        self.render_option = None
        self.view_control = None

        # Set widget properties
        self.setMinimumSize(800, 600)
        self.setStyleSheet("border: 1px solid gray;")
        self.setAlignment(Qt.AlignCenter)
        self.setScaledContents(True)

        # Mouse interaction
        self.last_mouse_pos = None
        self.setMouseTracking(True)

        # Initialize Open3D visualizer
        self.initialize_visualizer()

    def initialize_visualizer(self):
        """Initialize Open3D visualizer."""
        try:
            # Create offscreen visualizer
            self.vis = o3d.visualization.Visualizer()

            # Create offscreen window
            width, height = 800, 600
            self.vis.create_window(width=width, height=height, visible=False)

            # Get render options
            self.render_option = self.vis.get_render_option()
            self.render_option.background_color = np.array([0.1, 0.1, 0.1])
            self.render_option.point_size = 3.0
            self.render_option.show_coordinate_frame = True

            # Get view control
            self.view_control = self.vis.get_view_control()

            print("✓ Open3D visualizer initialized successfully")

        except Exception as e:
            print(f"✗ Failed to initialize Open3D visualizer: {e}")
            import traceback
            traceback.print_exc()

    def add_geometry(self, geometry):
        """Add geometry to the visualizer."""
        if not self.vis:
            print("✗ Visualizer not initialized")
            return

        try:
            # Clear existing geometries
            if self.geometry_added:
                self.vis.clear_geometries()

            # Add new geometry
            self.vis.add_geometry(geometry, reset_bounding_box=True)
            self.geometry_added = True
            self.point_cloud = geometry

            # Reset view to fit geometry
            if self.view_control:
                self.view_control.set_front([0, 0, -1])
                self.view_control.set_lookat([0, 0, 0])
                self.view_control.set_up([0, 1, 0])
                self.view_control.set_zoom(0.8)

            # Update display
            self.update_display()

            print("✓ Geometry added successfully")

        except Exception as e:
            print(f"✗ Failed to add geometry: {e}")
            import traceback
            traceback.print_exc()

    def update_display(self):
        """Update the display by capturing Open3D render and converting to Qt image."""
        if not self.vis or not self.geometry_added:
            return

        try:
            # Update Open3D renderer
            self.vis.poll_events()
            self.vis.update_renderer()

            # Capture the rendered image
            image = self.vis.capture_screen_float_buffer(do_render=True)

            if image is not None:
                # Convert to numpy array
                img_array = np.asarray(image)

                # Convert from float [0,1] to uint8 [0,255]
                if img_array.dtype != np.uint8:
                    img_array = (img_array * 255).astype(np.uint8)

                # Get dimensions
                height, width = img_array.shape[:2]

                # Ensure RGB format
                if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                    # RGB format - create QImage
                    q_image = QImage(img_array.data, width, height, width * 3, QImage.Format_RGB888)
                elif len(img_array.shape) == 3 and img_array.shape[2] == 4:
                    # RGBA format - create QImage
                    q_image = QImage(img_array.data, width, height, width * 4, QImage.Format_RGBA8888)
                else:
                    print(f"Unexpected image format: {img_array.shape}")
                    return

                # Convert to pixmap and display
                pixmap = QPixmap.fromImage(q_image)
                self.setPixmap(pixmap)

        except Exception as e:
            print(f"Display update error: {e}")

    def update_point_size(self, size):
        """Update point size."""
        if self.render_option:
            try:
                self.render_option.point_size = float(size)
                self.update_display()
            except Exception as e:
                print(f"Point size update error: {e}")

    def update_background_color(self, r, g, b):
        """Update background color."""
        if self.render_option:
            try:
                self.render_option.background_color = np.array([r, g, b])
                self.update_display()
            except Exception as e:
                print(f"Background color update error: {e}")

    def reset_view(self):
        """Reset the camera view."""
        if self.view_control:
            try:
                self.view_control.set_front([0, 0, -1])
                self.view_control.set_lookat([0, 0, 0])
                self.view_control.set_up([0, 1, 0])
                self.view_control.set_zoom(0.8)
                self.update_display()
            except Exception as e:
                print(f"Reset view error: {e}")

    def mousePressEvent(self, event):
        """Handle mouse press for camera interaction."""
        self.last_mouse_pos = (event.x(), event.y())

    def mouseMoveEvent(self, event):
        """Handle mouse move for camera rotation."""
        if hasattr(self, 'last_mouse_pos') and self.view_control:
            if event.buttons() & Qt.LeftButton:
                try:
                    # Calculate mouse movement
                    dx = event.x() - self.last_mouse_pos[0]
                    dy = event.y() - self.last_mouse_pos[1]

                    # Rotate camera based on mouse movement
                    self.view_control.rotate(dx * 2.0, dy * 2.0)
                    self.update_display()

                except Exception as e:
                    print(f"Mouse rotation error: {e}")

        self.last_mouse_pos = (event.x(), event.y())

    def wheelEvent(self, event):
        """Handle mouse wheel for zoom."""
        if self.view_control:
            try:
                # Get wheel delta
                delta = event.angleDelta().y() / 120.0

                # Zoom in/out
                if delta > 0:
                    self.view_control.scale(0.9)  # Zoom in
                else:
                    self.view_control.scale(1.1)  # Zoom out

                self.update_display()

            except Exception as e:
                print(f"Mouse wheel error: {e}")

    def resizeEvent(self, event):
        """Handle widget resize."""
        super().resizeEvent(event)

        if self.vis and event.size().width() > 0 and event.size().height() > 0:
            try:
                # Recreate visualizer with new size
                width = event.size().width()
                height = event.size().height()

                # Destroy old window and create new one
                self.vis.destroy_window()
                self.vis.create_window(width=width, height=height, visible=False)

                # Restore render options
                self.render_option = self.vis.get_render_option()
                self.render_option.background_color = np.array([0.1, 0.1, 0.1])
                self.render_option.point_size = 3.0
                self.render_option.show_coordinate_frame = True

                # Re-add geometry if it exists
                if self.point_cloud is not None:
                    self.vis.add_geometry(self.point_cloud, reset_bounding_box=False)
                    self.geometry_added = True

                # Restore view control
                self.view_control = self.vis.get_view_control()

                # Update display
                self.update_display()

            except Exception as e:
                print(f"Resize error: {e}")

    def closeEvent(self, event):
        """Clean up Open3D visualizer on close."""
        if self.vis:
            try:
                self.vis.destroy_window()
            except:
                pass
        event.accept()


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Open3D Qt Integration - Image Display Method")
        self.setGeometry(100, 100, 1200, 800)

        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Create main layout
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        # Create Open3D widget
        self.open3d_widget = Open3DWidget()

        # Create control panel
        control_panel = self.create_control_panel()

        # Add to main layout
        main_layout.addWidget(self.open3d_widget, 2)  # 2/3 of space
        main_layout.addWidget(control_panel, 1)       # 1/3 of space

        # Create sample point cloud
        self.create_sample_data()

        # Setup update timer for smooth interaction
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_visualization)
        self.timer.start(50)  # 20 FPS

    def create_control_panel(self):
        """Create the control panel with sliders and buttons."""
        panel = QWidget()
        panel.setMaximumWidth(300)
        layout = QVBoxLayout()
        panel.setLayout(layout)

        # Title
        title = QLabel("Controls")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-weight: bold; font-size: 16px; padding: 10px;")
        layout.addWidget(title)

        # Point Cloud Controls
        pc_group = QGroupBox("Point Cloud")
        pc_layout = QVBoxLayout()
        pc_group.setLayout(pc_layout)

        # Point size slider
        pc_layout.addWidget(QLabel("Point Size:"))
        self.point_size_slider = QSlider(Qt.Horizontal)
        self.point_size_slider.setRange(1, 20)
        self.point_size_slider.setValue(3)
        self.point_size_slider.valueChanged.connect(self.on_point_size_changed)
        pc_layout.addWidget(self.point_size_slider)

        self.point_size_label = QLabel("3.0")
        pc_layout.addWidget(self.point_size_label)

        # Number of points
        pc_layout.addWidget(QLabel("Number of Points:"))
        self.num_points_spin = QSpinBox()
        self.num_points_spin.setRange(100, 1000_000)
        self.num_points_spin.setValue(1000)
        self.num_points_spin.valueChanged.connect(self.on_num_points_changed)
        pc_layout.addWidget(self.num_points_spin)

        layout.addWidget(pc_group)

        # Background Color Controls
        bg_group = QGroupBox("Background")
        bg_layout = QVBoxLayout()
        bg_group.setLayout(bg_layout)

        # RGB sliders
        for color, initial in [("Red", 0.1), ("Green", 0.1), ("Blue", 0.1)]:
            bg_layout.addWidget(QLabel(f"{color}:"))
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(int(initial * 100))
            slider.valueChanged.connect(self.on_background_color_changed)
            bg_layout.addWidget(slider)

            setattr(self, f"{color.lower()}_slider", slider)

        layout.addWidget(bg_group)

        # Action buttons
        buttons_group = QGroupBox("Actions")
        buttons_layout = QVBoxLayout()
        buttons_group.setLayout(buttons_layout)

        regenerate_btn = QPushButton("Regenerate Point Cloud")
        regenerate_btn.clicked.connect(self.regenerate_point_cloud)
        buttons_layout.addWidget(regenerate_btn)

        reset_view_btn = QPushButton("Reset View")
        reset_view_btn.clicked.connect(self.reset_view)
        buttons_layout.addWidget(reset_view_btn)

        exit_btn = QPushButton("Exit")
        exit_btn.clicked.connect(self.close)
        buttons_layout.addWidget(exit_btn)

        layout.addWidget(buttons_group)

        # Add stretch to push everything to top
        layout.addStretch()

        return panel

    def create_sample_data(self):
        """Create sample point cloud data."""
        n_points = 1000

        # Create sphere-like point cloud
        phi = np.random.uniform(0, 2*np.pi, n_points)
        costheta = np.random.uniform(-1, 1, n_points)
        theta = np.arccos(costheta)
        r = np.random.uniform(0.8, 1.2, n_points)

        x = r * np.sin(theta) * np.cos(phi)
        y = r * np.sin(theta) * np.sin(phi)
        z = r * np.cos(theta)

        points = np.column_stack([x, y, z])

        # Create colors based on position
        colors = np.abs(points)  # Use absolute coordinates as colors
        colors = colors / np.max(colors)  # Normalize to [0,1]

        # Create Open3D point cloud
        self.point_cloud = o3d.geometry.PointCloud()
        self.point_cloud.points = o3d.utility.Vector3dVector(points)
        self.point_cloud.colors = o3d.utility.Vector3dVector(colors)

        # Add to visualizer
        self.open3d_widget.add_geometry(self.point_cloud)

    def on_point_size_changed(self, value):
        """Handle point size slider change."""
        size = float(value)
        self.point_size_label.setText(f"{size}")
        self.open3d_widget.update_point_size(size)

    def on_num_points_changed(self, value):
        """Handle number of points change."""
        # Regenerate with new number of points
        self.regenerate_point_cloud()

    def on_background_color_changed(self):
        """Handle background color change."""
        r = self.red_slider.value() / 100.0
        g = self.green_slider.value() / 100.0
        b = self.blue_slider.value() / 100.0

        self.open3d_widget.update_background_color(r, g, b)

    def regenerate_point_cloud(self):
        """Regenerate the point cloud with current parameters."""
        n_points = self.num_points_spin.value()

        # Create new random point cloud
        points = np.random.rand(n_points, 3) - 0.5  # Center around origin
        points *= 2  # Scale

        # Create rainbow colors
        colors = np.zeros_like(points)
        colors[:, 0] = (points[:, 0] + 1) / 2  # Red based on X
        colors[:, 1] = (points[:, 1] + 1) / 2  # Green based on Y
        colors[:, 2] = (points[:, 2] + 1) / 2  # Blue based on Z

        # Update point cloud
        self.point_cloud.points = o3d.utility.Vector3dVector(points)
        self.point_cloud.colors = o3d.utility.Vector3dVector(colors)

        # Update visualizer
        self.open3d_widget.add_geometry(self.point_cloud)

    def reset_view(self):
        """Reset the view to default."""
        self.open3d_widget.reset_view()

    def update_visualization(self):
        """Update the visualization (called by timer)."""
        # This timer ensures smooth updates when interacting
        pass

    def closeEvent(self, event):
        """Handle window close event."""
        self.timer.stop()
        # Let the widget handle its own cleanup
        event.accept()


def test_dependencies():
    """Test if all required dependencies are available."""
    missing = []

    try:
        import PyQt5
        print("✓ PyQt5 available")
    except ImportError:
        missing.append("PyQt5")

    try:
        import OpenGL
        print("✓ PyOpenGL available")
    except ImportError:
        missing.append("PyOpenGL")

    try:
        import open3d
        print(f"✓ Open3D available (version: {open3d.__version__})")
    except ImportError:
        missing.append("open3d")

    if missing:
        print(f"\n✗ Missing dependencies: {', '.join(missing)}")
        print("\nInstall with:")
        for dep in missing:
            if dep == "PyQt5":
                print("  pip install PyQt5")
            elif dep == "PyOpenGL":
                print("  pip install PyOpenGL PyOpenGL_accelerate")
            else:
                print(f"  pip install {dep}")
        return False

    return True


def main():
    """Main function."""
    print("Open3D Qt OpenGL Integration Test")
    print("=" * 40)

    # Test dependencies
    if not test_dependencies():
        return

    print("\nStarting Qt application...")

    # Create Qt application
    app = QApplication(sys.argv)

    # Create main window
    window = MainWindow()
    window.show()

    print("✓ Application started successfully!")
    print("Use the controls on the right to interact with the 3D visualization.")

    # Run application
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
