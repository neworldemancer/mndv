"""Visualize multiple arrays of n-D scatter plot using Qt GUI with embedded Open3D visualization."""

import sys
import numpy as np
import open3d as o3d
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton, QSlider,
                             QGroupBox, QSpinBox, QDoubleSpinBox, QCheckBox)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtWidgets import QLabel as QImageLabel


def create_pointcloud(points):
    """Create an Open3D PointCloud from points with xyzsc."""
    pc = o3d.geometry.PointCloud()
    xyz = np.asarray(points[:, :3], dtype=np.float32)
    pc.points = o3d.utility.Vector3dVector(xyz)
    pc.normals = o3d.utility.Vector3dVector(-xyz)  # Dummy normals

    # Handle color
    c = points[:, 4]
    if isinstance(c[0], np.float32 | np.float64):
        c = c.astype(np.int32)
    if np.issubdtype(c.dtype, np.integer):
        # Assume packed RGB int
        r = ((c.astype(np.uint32) >> 16) & 255) / 255.0
        g = ((c.astype(np.uint32) >> 8) & 255) / 255.0
        b = (c.astype(np.uint32) & 255) / 255.0
        colors = np.stack([r, g, b], axis=1)
    else:
        # Assume already Nx3
        colors = np.array(list(c), dtype=np.float32)
    pc.colors = o3d.utility.Vector3dVector(colors)
    return pc


def update_pointcloud(pc, points, vecs):
    """Update an existing PointCloud's points and colors."""
    xyz = np.asarray(points[:, :3], dtype=np.float32)
    pc.points = o3d.utility.Vector3dVector(xyz)
    pc.normals = o3d.utility.Vector3dVector(vecs)  # Dummy normals
    c = points[:, 4]
    if isinstance(c[0], np.float32 | np.float64):
        c = c.astype(np.int32)

    if np.issubdtype(c.dtype, np.integer):
        r = ((c.astype(np.uint32) >> 16) & 255) / 255.0
        g = ((c.astype(np.uint32) >> 8) & 255) / 255.0
        b = (c.astype(np.uint32) & 255) / 255.0
        colors = np.stack([r, g, b], axis=1)
    else:
        colors = np.array(list(c), dtype=np.float32)
    pc.colors = o3d.utility.Vector3dVector(colors)


class Open3DVisualizationWidget(QImageLabel):
    """Widget for Open3D visualization using Qt image display with xyzsc array support."""

    def __init__(self, parent=None, xyzsc_list=None):
        super().__init__(parent)
        self.vis = None
        self.geometry_added = False
        self.point_cloud = None
        self.render_option = None
        self.view_control = None

        # Data management
        self.xyzsc_list = xyzsc_list or []
        self.current_idx = 0

        # State preservation for user settings
        self.preserve_view_state = True
        self.manual_point_size_set = False
        self.saved_camera_params = None

        # Set widget properties
        self.setMinimumSize(800, 600)
        self.setStyleSheet("border: 1px solid gray;")
        self.setAlignment(Qt.AlignCenter)
        self.setScaledContents(True)

        # Mouse interaction
        self.last_mouse_pos = None
        self.setMouseTracking(True)
        self.zoom = 1.0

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

    def set_xyzsc_data(self, xyzsc_list):
        """Set the list of xyzsc arrays to visualize."""
        self.xyzsc_list = xyzsc_list
        self.current_idx = 0
        if xyzsc_list:
            self.update_current_array()

    def update_current_array(self):
        """Update visualization with current array index."""
        if not self.xyzsc_list or not self.vis:
            return

        try:
            # Save current camera parameters if preserving view state
            saved_params = None
            saved_window_size = None
            if self.preserve_view_state and self.view_control and self.geometry_added:
                try:
                    saved_params = self.view_control.convert_to_pinhole_camera_parameters()
                    # Also save the current window size
                    saved_window_size = (self.vis.get_render_option().window_width if hasattr(self.vis.get_render_option(), 'window_width') else 800,
                                        self.vis.get_render_option().window_height if hasattr(self.vis.get_render_option(), 'window_height') else 600)
                except Exception as e:
                    print(f"Failed to save camera parameters: {e}")
                    saved_params = None

            # Get current array and next array for vector calculation
            current_arr = self.xyzsc_list[self.current_idx]
            next_arr = self.xyzsc_list[(self.current_idx + 1) % len(self.xyzsc_list)]
            v_arr = (next_arr - current_arr)[:, :3]

            # Clear existing geometries
            if self.geometry_added:
                self.vis.clear_geometries()

            # Create or update point cloud
            if self.point_cloud is None:
                self.point_cloud = create_pointcloud(current_arr)
            else:
                update_pointcloud(self.point_cloud, current_arr, v_arr)

            # Add geometry to visualizer - don't reset bounding box if preserving view
            self.vis.add_geometry(self.point_cloud, reset_bounding_box=not self.preserve_view_state)
            self.geometry_added = True

            # Only reset view if not preserving state or if first time
            if not self.preserve_view_state or saved_params is None:
                if self.view_control:
                    self.view_control.set_front([0, 0, -1])
                    self.view_control.set_lookat([0, 0, 0])
                    self.view_control.set_up([0, 1, 0])
                    self.view_control.set_zoom(self.zoom)
            else:
                # Only restore saved camera parameters if window size matches or is close
                try:
                    current_size = self.size()
                    if saved_window_size and abs(current_size.width() - saved_window_size[0]) < 100 and abs(current_size.height() - saved_window_size[1]) < 100:
                        self.view_control.convert_from_pinhole_camera_parameters(saved_params)
                    else:
                        # Window size changed significantly, just preserve zoom level
                        if self.view_control:
                            self.view_control.set_front([0, 0, -1])
                            self.view_control.set_lookat([0, 0, 0])
                            self.view_control.set_up([0, 1, 0])
                            self.view_control.set_zoom(self.zoom)
                except Exception as e:
                    print(f"Failed to restore camera parameters: {e}")
                    # Fallback to default view
                    if self.view_control:
                        self.view_control.set_front([0, 0, -1])
                        self.view_control.set_lookat([0, 0, 0])
                        self.view_control.set_up([0, 1, 0])
                        self.view_control.set_zoom(self.zoom)

            # Update display
            self.update_display()

            print(f"✓ Updated to array {self.current_idx}/{len(self.xyzsc_list)-1}")

        except Exception as e:
            print(f"✗ Failed to update array: {e}")
            import traceback
            traceback.print_exc()

    def set_array_index(self, idx):
        """Set the current array index."""
        if 0 <= idx < len(self.xyzsc_list):
            self.current_idx = idx
            self.update_current_array()

    def get_current_point_size_suggestion(self):
        """Get suggested point size based on current array."""
        if self.xyzsc_list and self.current_idx < len(self.xyzsc_list):
            arr = self.xyzsc_list[self.current_idx]
            return float(np.mean(arr[:, 3]) * 100) * 2
        return 3.0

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

    def update_lighting(self, enabled):
        """Update lighting state."""
        if self.render_option:
            try:
                self.render_option.light_on = enabled
                self.update_display()
                print(f"✓ Lighting {'enabled' if enabled else 'disabled'}")
            except Exception as e:
                print(f"Lighting update error: {e}")

    def update_normals_display(self, enabled):
        """Update normals display state."""
        if self.render_option:
            try:
                self.render_option.point_show_normal = enabled
                self.update_display()
                print(f"✓ Normals {'shown' if enabled else 'hidden'}")
            except Exception as e:
                print(f"Normals display update error: {e}")

    def reset_view(self):
        """Reset the camera view."""
        if self.view_control:
            try:
                self.view_control.set_front([0, 0, -1])
                self.view_control.set_lookat([0, 0, 0])
                self.view_control.set_up([0, 1, 0])
                self.view_control.set_zoom(self.zoom)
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
                print(delta)
                # Zoom in/out (fixed logic)
                # get curent zoom
                # current_zoom = self.view_control.get_zoom()
                # print(f"Current zoom: {current_zoom}")
                # new_zoom = current_zoom * (1.1 if delta > 0 else 0.9)
                # print(f"New zoom: {new_zoom}")
                factor = delta / 120.0 + 1.0
                self.zoom *= factor
                self.view_control.set_zoom(self.zoom)

                # if delta > 0:
                #     self.view_control.scale(1.1)  # Zoom in (make larger)
                # else:
                #     self.view_control.scale(0.9)  # Zoom out (make smaller)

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
                self.render_option.background_color = np.array([0.8, 0.75, 0.82])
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
    """Main application window for XYZSC array visualization."""

    def __init__(self, xyzsc_list=None):
        super().__init__()
        self.setWindowTitle("Open3D XYZSC Array Viewer - Qt Integration")
        self.setGeometry(100, 100, 1400, 900)

        # Store data
        self.xyzsc_list = xyzsc_list or []

        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Create main layout
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        # Create Open3D widget
        self.open3d_widget = Open3DVisualizationWidget(xyzsc_list=self.xyzsc_list)

        # Create control panel
        control_panel = self.create_control_panel()

        # Add to main layout
        main_layout.addWidget(self.open3d_widget, 3)  # 3/4 of space
        main_layout.addWidget(control_panel, 1)       # 1/4 of space

        # If no data provided, generate test data automatically
        if not self.xyzsc_list:
            print("Generating test data...")
            print("No data provided, generating test data automatically...")
            self.generate_test_data()
        else:
            # Set data if provided
            print("Using provided data...")
            self.open3d_widget.set_xyzsc_data(self.xyzsc_list)
            self.update_array_controls()

        # Setup update timer for smooth interaction
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_visualization)
        self.timer.start(50)  # 20 FPS

    def create_control_panel(self):
        """Create the control panel with sliders and buttons."""
        panel = QWidget()
        panel.setMaximumWidth(350)
        layout = QVBoxLayout()
        panel.setLayout(layout)

        # Title
        title = QLabel("XYZSC Array Controls")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-weight: bold; font-size: 16px; padding: 10px;")
        layout.addWidget(title)

        # Array Navigation Controls
        array_group = QGroupBox("Array Navigation")
        array_layout = QVBoxLayout()
        array_group.setLayout(array_layout)

        # Array index slider
        array_layout.addWidget(QLabel("Array Index:"))
        self.array_slider = QSlider(Qt.Horizontal)
        self.array_slider.setRange(0, max(0, len(self.xyzsc_list) - 1))
        self.array_slider.setValue(0)
        self.array_slider.valueChanged.connect(self.on_array_changed)
        array_layout.addWidget(self.array_slider)

        self.array_label = QLabel("Array: 0/0")
        array_layout.addWidget(self.array_label)

        layout.addWidget(array_group)

        # Point Cloud Controls
        pc_group = QGroupBox("Point Cloud")
        pc_layout = QVBoxLayout()
        pc_group.setLayout(pc_layout)

        # Point size slider
        pc_layout.addWidget(QLabel("Point Size:"))
        self.point_size_slider = QSlider(Qt.Horizontal)
        self.point_size_slider.setRange(1, 50)
        self.point_size_slider.setValue(6)
        self.point_size_slider.valueChanged.connect(self.on_point_size_changed)
        pc_layout.addWidget(self.point_size_slider)

        self.point_size_label = QLabel("6.0")
        pc_layout.addWidget(self.point_size_label)

        # Show normals checkbox
        self.show_normals_cb = QCheckBox("Show Normals")
        self.show_normals_cb.setChecked(True)
        self.show_normals_cb.stateChanged.connect(self.on_show_normals_changed)
        pc_layout.addWidget(self.show_normals_cb)

        # Light checkbox
        self.light_cb = QCheckBox("Enable Lighting")
        self.light_cb.setChecked(True)
        self.light_cb.stateChanged.connect(self.on_light_changed)
        pc_layout.addWidget(self.light_cb)

        layout.addWidget(pc_group)

        # Background Color Controls
        bg_group = QGroupBox("Background")
        bg_layout = QVBoxLayout()
        bg_group.setLayout(bg_layout)

        # RGB sliders
        for color, initial in [("Red", 0.8), ("Green", 0.75), ("Blue", 0.83)]:
            bg_layout.addWidget(QLabel(f"{color}:"))
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(int(initial * 100))
            slider.valueChanged.connect(self.on_background_color_changed)
            bg_layout.addWidget(slider)

            setattr(self, f"{color.lower()}_slider", slider)

        layout.addWidget(bg_group)

        # Animation controls
        anim_group = QGroupBox("Animation")
        anim_layout = QVBoxLayout()
        anim_group.setLayout(anim_layout)

        self.auto_play_cb = QCheckBox("Auto Play")
        self.auto_play_cb.stateChanged.connect(self.on_auto_play_changed)
        anim_layout.addWidget(self.auto_play_cb)

        anim_layout.addWidget(QLabel("Speed (FPS):"))
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setRange(1, 30)
        self.speed_slider.setValue(5)
        self.speed_slider.valueChanged.connect(self.on_speed_changed)
        anim_layout.addWidget(self.speed_slider)

        self.speed_label = QLabel("5 FPS")
        anim_layout.addWidget(self.speed_label)

        layout.addWidget(anim_group)

        # Action buttons
        buttons_group = QGroupBox("Actions")
        buttons_layout = QVBoxLayout()
        buttons_group.setLayout(buttons_layout)

        reset_view_btn = QPushButton("Reset View")
        reset_view_btn.clicked.connect(self.reset_view)
        buttons_layout.addWidget(reset_view_btn)

        generate_test_btn = QPushButton("Generate Test Data")
        generate_test_btn.clicked.connect(self.generate_test_data)
        buttons_layout.addWidget(generate_test_btn)

        exit_btn = QPushButton("Exit")
        exit_btn.clicked.connect(self.close)
        buttons_layout.addWidget(exit_btn)

        layout.addWidget(buttons_group)

        # Add stretch to push everything to top
        layout.addStretch()

        # Animation timer
        self.animation_timer = QTimer()
        self.animation_timer.timeout.connect(self.advance_array)

        return panel

    def update_array_controls(self):
        """Update array control widgets based on current data."""
        if self.xyzsc_list:
            self.array_slider.setRange(0, len(self.xyzsc_list) - 1)
            self.array_label.setText(f"Array: 0/{len(self.xyzsc_list)-1}")

            # Update point size suggestion
            suggested_size = self.open3d_widget.get_current_point_size_suggestion()
            self.point_size_slider.setValue(int(suggested_size))
            self.point_size_label.setText(f"{suggested_size:.1f}")
        else:
            self.array_slider.setRange(0, 0)
            self.array_label.setText("Array: 0/0")

    def on_array_changed(self, value):
        """Handle array index slider change."""
        if self.xyzsc_list:
            self.open3d_widget.set_array_index(value)
            self.array_label.setText(f"Array: {value}/{len(self.xyzsc_list)-1}")

            # Only update point size suggestion if not manually set
            if not self.open3d_widget.manual_point_size_set:
                suggested_size = self.open3d_widget.get_current_point_size_suggestion()
                self.point_size_slider.setValue(int(suggested_size))
                self.point_size_label.setText(f"{suggested_size:.1f}")

    def on_point_size_changed(self, value):
        """Handle point size slider change."""
        size = float(value)
        self.point_size_label.setText(f"{size}")
        self.open3d_widget.update_point_size(size)
        # Mark that point size has been manually set
        self.open3d_widget.manual_point_size_set = True

    def on_show_normals_changed(self, state):
        """Handle show normals checkbox change."""
        # This would require additional Open3D functionality to show/hide normals
        enabled = state == Qt.Checked
        self.open3d_widget.update_normals_display(enabled)

    def on_light_changed(self, state):
        """Handle light checkbox change."""
        enabled = state == Qt.Checked
        self.open3d_widget.update_lighting(enabled)

    def on_background_color_changed(self):
        """Handle background color change."""
        r = self.red_slider.value() / 100.0
        g = self.green_slider.value() / 100.0
        b = self.blue_slider.value() / 100.0

        self.open3d_widget.update_background_color(r, g, b)

    def on_auto_play_changed(self, state):
        """Handle auto play checkbox change."""
        if state == Qt.Checked:
            fps = self.speed_slider.value()
            interval = int(1000 / fps)
            self.animation_timer.start(interval)
        else:
            self.animation_timer.stop()

    def on_speed_changed(self, value):
        """Handle animation speed change."""
        self.speed_label.setText(f"{value} FPS")
        if self.auto_play_cb.isChecked():
            interval = int(1000 / value)
            self.animation_timer.start(interval)

    def advance_array(self):
        """Advance to next array for animation."""
        if self.xyzsc_list:
            current = self.array_slider.value()
            next_idx = (current + 1) % len(self.xyzsc_list)
            self.array_slider.setValue(next_idx)

    def reset_view(self):
        """Reset the view to default."""
        self.open3d_widget.reset_view()

    def generate_test_data(self):
        """Generate test data similar to vis_v1.py."""
        print("Generating test data...")

        n = 10000
        xyz = np.random.rand(n, 3) * 10
        s = np.random.rand(n, 1) * 0.5 + 0.1
        s *= 0.1
        c = np.random.randint(0, 0xFFFFFF, size=(n, 1))

        xyzsc_list = []
        n_r = 15
        for phi in np.linspace(0, 2*np.pi*n_r, 90*n_r):
            # rotate around z-axis the xyz:
            rot = np.array([[np.cos(phi), -np.sin(phi), 0],
                            [np.sin(phi),  np.cos(phi), 0],
                            [0,            0,           1]])

            xyz_rot = xyz @ rot.T
            arr = np.hstack((xyz_rot, s, c))
            xyzsc_list.append(arr)

        # Set new data
        self.xyzsc_list = xyzsc_list
        self.open3d_widget.set_xyzsc_data(xyzsc_list)
        self.update_array_controls()

        print(f"✓ Generated {len(xyzsc_list)} arrays with {n} points each")

    def update_visualization(self):
        """Update the visualization (called by timer)."""
        # This timer ensures smooth updates when interacting
        pass

    def closeEvent(self, event):
        """Handle window close event."""
        self.timer.stop()
        self.animation_timer.stop()
        # Let the widget handle its own cleanup
        event.accept()


def vis_app(xyzsc_list):
    """Main app function to visualize arrays of xyzsc using Qt GUI with embedded Open3D."""

    # Create Qt application
    app = QApplication(sys.argv)

    # Create main window with data
    window = MainWindow(xyzsc_list)
    window.show()

    print("✓ Qt application started successfully!")
    print("Use the controls on the right to interact with the 3D visualization.")
    print("- Array slider: Navigate through different arrays")
    print("- Point size: Adjust point rendering size")
    print("- Auto play: Animate through arrays automatically")
    print("- Mouse: Left-click and drag to rotate, wheel to zoom")

    # Run application
    sys.exit(app.exec_())


def test_dependencies():
    """Test if all required dependencies are available."""
    missing = []

    try:
        import PyQt5
        print("✓ PyQt5 available")
    except ImportError:
        missing.append("PyQt5")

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
            else:
                print(f"  pip install {dep}")
        return False

    return True


def main():
    """Test dummy data visualization."""
    print("Open3D XYZSC Array Viewer v2.0")
    print("=" * 40)

    # Test dependencies
    if not test_dependencies():
        return

    print("\nGenerating sample data...")

    n = 50000
    xyz = np.random.rand(n, 3) * 10
    s = np.random.rand(n, 1) * 0.5 + 0.1
    s *= 0.1
    c = np.random.randint(0, 0xFFFFFF, size=(n, 1))

    xyzsc_list = []
    n_r = 15
    for phi in np.linspace(0, 2*np.pi*n_r, 45*n_r):  # Reduced for faster loading
        # rotate around z-axis the xyz:
        rot = np.array([[np.cos(phi), -np.sin(phi), 0],
                        [np.sin(phi),  np.cos(phi), 0],
                        [0,            0,           1]])

        xyz_rot = xyz @ rot.T
        arr = np.hstack((xyz_rot, s, c))
        xyzsc_list.append(arr)

    print(f"✓ Generated {len(xyzsc_list)} arrays with {n} points each")

    # Start visualization
    vis_app(xyzsc_list)


if __name__ == "__main__":
    print("Open3D version:", o3d.__version__)
    main()
