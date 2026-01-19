"""
Visualize multiple arrays of n-D scatter plot using Qt GUI with embedded Open3D visualization.

First version: 2026-02-14 by Dr. Mykhailo Vladymyrov (MV), DSL, UniBe 2026
It was initially vibecoded, then rewritten, fixed, debugged and improved by MV.
In vibecoding GCP and CC were used as helpers.

v3.1: Code review improvements - bug fixes, code cleanup, pan support, UI consistency
v3.2: Separate point cloud and normal visualization with independent size controls
v3.4: Performance optimization - use update_geometry() instead of clear/add cycle
v3.4: Fix startup visibility and resize issues
v3.5.2: 2x2 grid of independent viewports, each with own Open3D visualizer
"""

import sys

import numpy as np
import open3d as o3d

# Global counter for tracking visualizer creation order
_VIS_COUNTER = 0
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QGridLayout, QLabel, QPushButton, QSlider,
                             QGroupBox, QCheckBox)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtWidgets import QLabel as QImageLabel

# Constants
DEFAULT_BACKGROUND = np.array([0.1, 0.1, 0.1])
DEFAULT_POINT_SIZE_MULTIPLIER = 1.0
POINT_SIZE_SLIDER_MIN = 1
POINT_SIZE_SLIDER_MAX = 300
POINT_SIZE_SLIDER_DEFAULT = 20  # 20/20 = 1.0x

DEFAULT_NORMAL_SIZE_MULTIPLIER = 0.1
NORMAL_SIZE_SLIDER_MIN = 1
NORMAL_SIZE_SLIDER_MAX = 2000
NORMAL_SIZE_SLIDER_DEFAULT = 100  # 100/1000 = 0.1x (range: 0.001x to 2x)

DEFAULT_NORMAL_COLOR = 0.0  # 0.0 = black, 1.0 = white
NORMAL_COLOR_SLIDER_MIN = 0
NORMAL_COLOR_SLIDER_MAX = 100
NORMAL_COLOR_SLIDER_DEFAULT = 0  # black

N_POINTS = 50_000
NUM_VIEWPORTS = 4


def _unpack_colors(c):
    """Convert color column to Nx3 RGB float array.

    Handles both packed RGB integers (0xRRGGBB) and float arrays.
    """
    if len(c) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    # Check if values are floats that should be converted to int
    if isinstance(c[0], (np.floating, float)):
        c = c.astype(np.int32)

    if np.issubdtype(c.dtype, np.integer):
        # Packed RGB int format
        c_uint = c.astype(np.uint32)
        r = ((c_uint >> 16) & 255) / 255.0
        g = ((c_uint >> 8) & 255) / 255.0
        b = (c_uint & 255) / 255.0
        return np.stack([r, g, b], axis=1).astype(np.float32)
    else:
        # Assume already Nx3
        return np.array(list(c), dtype=np.float32)


def create_pointcloud(points):
    """Create an Open3D PointCloud from points with xyzsc."""
    pc = o3d.geometry.PointCloud()
    xyz = np.asarray(points[:, :3], dtype=np.float32)
    pc.points = o3d.utility.Vector3dVector(xyz)

    colors = _unpack_colors(points[:, 4])
    pc.colors = o3d.utility.Vector3dVector(colors)
    return pc


def update_pointcloud(pc, points):
    """Update an existing PointCloud's points and colors."""
    xyz = np.asarray(points[:, :3], dtype=np.float32)
    pc.points = o3d.utility.Vector3dVector(xyz)

    colors = _unpack_colors(points[:, 4])
    pc.colors = o3d.utility.Vector3dVector(colors)


def create_normal_lines(points, normals, scale=1.0, color=0.0):
    """Create LineSet for normal visualization.

    Args:
        points: Nx3 array of point positions
        normals: Nx3 array of normal vectors
        scale: multiplier for normal length
        color: grayscale value 0.0 (black) to 1.0 (white)

    Returns:
        Open3D LineSet geometry
    """
    line_set = o3d.geometry.LineSet()
    n = len(points)

    # Lines go from point to point + normal*scale
    start_points = np.asarray(points, dtype=np.float64)
    end_points = start_points + np.asarray(normals, dtype=np.float64) * scale

    all_points = np.vstack([start_points, end_points])
    lines = [[i, i + n] for i in range(n)]

    line_set.points = o3d.utility.Vector3dVector(all_points)
    line_set.lines = o3d.utility.Vector2iVector(lines)

    # Grayscale color for all lines
    colors = np.full((n, 3), color, dtype=np.float64)
    line_set.colors = o3d.utility.Vector3dVector(colors)

    return line_set


def update_normal_lines(line_set, points, normals, scale=1.0, color=0.0):
    """Update existing LineSet with new points/normals/color."""
    n = len(points)
    start_points = np.asarray(points, dtype=np.float64)
    end_points = start_points + np.asarray(normals, dtype=np.float64) * scale

    all_points = np.vstack([start_points, end_points])
    line_set.points = o3d.utility.Vector3dVector(all_points)

    # Update colors
    colors = np.full((n, 3), color, dtype=np.float64)
    line_set.colors = o3d.utility.Vector3dVector(colors)


class Open3DVisualizationWidget(QImageLabel):
    """Widget for Open3D visualization using Qt image display with xyzsc array support."""

    def __init__(self, widget_idx=0, parent=None):
        super().__init__(parent)
        self.widget_idx = widget_idx  # Index in the 2x2 grid (0-3)
        self.vis = None
        self.geometry_added = False
        self.point_cloud = None
        self.line_set = None  # LineSet for normals
        self._line_set_in_vis = False  # Track if line_set is added to visualizer
        self._resizing = False  # Guard against recursive resize
        self.render_option = None
        self.view_control = None

        # Data management
        self.xyzsc_list = []
        self.current_idx = 0
        self._current_normals = None  # Store current normals for rebuilding

        # Set widget properties
        self.setMinimumSize(300, 225)
        self.setStyleSheet("border: 1px solid gray;")
        self.setAlignment(Qt.AlignCenter)
        self.setScaledContents(True)

        # Mouse interaction
        self.last_mouse_pos = None
        self.setMouseTracking(True)
        self.zoom = 1.0

        # State storage for user settings
        self._current_point_size_multiplier = DEFAULT_POINT_SIZE_MULTIPLIER
        self._current_background_color = DEFAULT_BACKGROUND.copy()
        self._show_coordinate_frame = False
        self._lighting_enabled = False
        self._show_normals = False
        self._normal_size_multiplier = DEFAULT_NORMAL_SIZE_MULTIPLIER
        self._normal_color = DEFAULT_NORMAL_COLOR

        # Camera state storage
        self._saved_camera_params = None
        self._camera_has_been_set = False
        self._perspective_enabled = True

        # Initialize Open3D visualizer
        self.initialize_visualizer()

    def _save_camera_state(self):
        """Save current camera state using pinhole camera parameters."""
        # Only works in perspective mode (pinhole camera doesn't support orthographic)
        if self.view_control and self.geometry_added and self._perspective_enabled:
            try:
                self._saved_camera_params = self.view_control.convert_to_pinhole_camera_parameters()
                return True
            except Exception:
                pass  # Silently fail - orthographic mode can't save camera params
        return False

    def _restore_camera_state(self):
        """Restore saved camera state if available."""
        if self._saved_camera_params and self.view_control:
            try:
                self.view_control.convert_from_pinhole_camera_parameters(
                    self._saved_camera_params, allow_arbitrary=True
                )
                return True
            except Exception as e:
                print(f"[WARN] Could not restore camera state: {e}")
        return False

    def _apply_default_view(self):
        """Apply the default camera view."""
        if self.view_control:
            self.view_control.set_front([0, 0, -1])
            self.view_control.set_lookat([0, 0, 0])
            self.view_control.set_up([0, 1, 0])
            self.view_control.set_zoom(self.zoom)

    def _apply_render_settings(self):
        """Apply all user-configured render settings to the current render_option."""
        if self.render_option:
            self.render_option.background_color = self._current_background_color.copy()
            self.render_option.point_size = self._calculate_point_size()
            self.render_option.show_coordinate_frame = self._show_coordinate_frame
            self.render_option.light_on = self._lighting_enabled
            # Always disable built-in normal display - we use LineSet instead
            self.render_option.point_show_normal = False

    def _get_frame_base_size(self):
        """Get the base point size from current frame's 's' column."""
        if self.xyzsc_list and self.current_idx < len(self.xyzsc_list):
            arr = self.xyzsc_list[self.current_idx]
            return float(np.mean(arr[:, 3]) * 100) * 2
        return 3.0

    def _calculate_point_size(self):
        """Calculate actual point size = base * multiplier."""
        base = self._get_frame_base_size()
        return base * self._current_point_size_multiplier

    def _rebuild_normal_lines(self):
        """Rebuild LineSet with current normals, scale, and color."""
        if self._current_normals is None or self.point_cloud is None:
            return

        points = np.asarray(self.point_cloud.points)
        if self.line_set is None:
            self.line_set = create_normal_lines(
                points, self._current_normals, self._normal_size_multiplier, self._normal_color
            )
        else:
            update_normal_lines(
                self.line_set, points, self._current_normals, self._normal_size_multiplier, self._normal_color
            )

    def _log_prefix(self):
        """Return log prefix with widget index and vis ID."""
        return f"[W{self.widget_idx}/VIS-{self._vis_id}]"

    def initialize_visualizer(self):
        """Initialize Open3D visualizer."""
        global _VIS_COUNTER
        _VIS_COUNTER += 1
        self._vis_id = _VIS_COUNTER

        try:
            print(f"{self._log_prefix()} Creating visualizer...")
            self.vis = o3d.visualization.Visualizer()
            width, height = 800, 600
            self.vis.create_window(width=width, height=height, visible=False)
            print(f"{self._log_prefix()} Window created (visible=False)")

            self.vis.poll_events()
            self.vis.update_renderer()
            print(f"{self._log_prefix()} poll_events + update_renderer called")

            self.render_option = self.vis.get_render_option()
            self._apply_render_settings()
            self.view_control = self.vis.get_view_control()

            # Try to get GL context info if available
            self._log_gl_context_info("initialize")

            print(f"{self._log_prefix()} Initialized successfully")

        except Exception as e:
            print(f"{self._log_prefix()} FAIL: {e}")
            import traceback
            traceback.print_exc()

    def _log_gl_context_info(self, caller):
        """Log GL context information for debugging."""
        try:
            # Try to get OpenGL info via PyOpenGL if available
            try:
                from OpenGL import GL
                vendor = GL.glGetString(GL.GL_VENDOR)
                renderer = GL.glGetString(GL.GL_RENDERER)
                version = GL.glGetString(GL.GL_VERSION)
                print(f"{self._log_prefix()} GL ({caller}): vendor={vendor}, renderer={renderer}, version={version}")
            except ImportError:
                print(f"{self._log_prefix()} GL ({caller}): PyOpenGL not available for context check")
            except Exception as e:
                print(f"{self._log_prefix()} GL ({caller}): No active GL context or error: {e}")
        except Exception as e:
            print(f"{self._log_prefix()} GL ({caller}): Exception: {e}")

    def set_xyzsc_data(self, xyzsc_list):
        """Set the list of xyzsc arrays to visualize."""
        print(f"{self._log_prefix()} set_xyzsc_data: {len(xyzsc_list)} arrays")

        # Clear existing geometries when loading new data
        if self.geometry_added:
            self.vis.clear_geometries()
            self.geometry_added = False
            self._line_set_in_vis = False

        self.xyzsc_list = xyzsc_list
        self.current_idx = 0
        self.point_cloud = None
        self.line_set = None

        self._saved_camera_params = None
        self._camera_has_been_set = False

        if xyzsc_list:
            self.update_current_array()

    def update_current_array(self):
        """Update visualization with current array index."""
        if not self.xyzsc_list or not self.vis:
            return

        try:
            import time
            t0 = time.perf_counter()

            current_arr = self.xyzsc_list[self.current_idx]
            xyz = current_arr[:, :3]
            self._current_normals = -xyz
            t1 = time.perf_counter()

            if self.point_cloud is None:
                # First time: create and add geometry
                self.point_cloud = create_pointcloud(current_arr)
                self.vis.add_geometry(self.point_cloud, reset_bounding_box=True)
                self.geometry_added = True
                self._apply_default_view()
            else:
                # Subsequent updates: update in place (no clear/add cycle)
                update_pointcloud(self.point_cloud, current_arr)
                self.vis.update_geometry(self.point_cloud)
            t2 = time.perf_counter()

            # Update normal lines
            self._rebuild_normal_lines()
            if self._show_normals and self.line_set is not None:
                if self._line_set_in_vis:
                    self.vis.update_geometry(self.line_set)
                else:
                    self.vis.add_geometry(self.line_set, reset_bounding_box=False)
                    self._line_set_in_vis = True
            t3 = time.perf_counter()

            if self.render_option:
                self.render_option.point_size = self._calculate_point_size()

            self.update_display()
            t4 = time.perf_counter()

            print(f"{self._log_prefix()} TIMING: data:{(t1-t0)*1000:.1f} geom:{(t2-t1)*1000:.1f} "
                  f"normals:{(t3-t2)*1000:.1f} display:{(t4-t3)*1000:.1f} "
                  f"TOTAL:{(t4-t0)*1000:.1f}ms")

        except Exception as e:
            print(f"[FAIL] Failed to update array: {e}")
            import traceback
            traceback.print_exc()

    def set_array_index(self, idx):
        """Set the current array index."""
        if 0 <= idx < len(self.xyzsc_list):
            self.current_idx = idx
            self.update_current_array()

    def update_display(self):
        """Update the display by capturing Open3D render and converting to Qt image."""
        if not self.vis or not self.geometry_added:
            return

        try:
            self._log_gl_context_info("pre-render")

            self.vis.poll_events()
            self.vis.update_renderer()

            image = self.vis.capture_screen_float_buffer(do_render=True)

            if image is not None:
                img_array = np.asarray(image)

                # Log buffer stats to see if we got real pixels
                pixel_sum = np.sum(img_array)
                pixel_max = np.max(img_array) if img_array.size > 0 else 0
                pixel_min = np.min(img_array) if img_array.size > 0 else 0
                print(f"{self._log_prefix()} Buffer: shape={img_array.shape}, "
                      f"sum={pixel_sum:.1f}, min={pixel_min:.3f}, max={pixel_max:.3f}, "
                      f"has_content={pixel_sum > 0}")

                if img_array.dtype != np.uint8:
                    img_array = (img_array * 255).astype(np.uint8)

                img_array = np.ascontiguousarray(img_array)
                height, width = img_array.shape[:2]

                if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                    q_image = QImage(img_array.data, width, height, width * 3, QImage.Format_RGB888)
                elif len(img_array.shape) == 3 and img_array.shape[2] == 4:
                    q_image = QImage(img_array.data, width, height, width * 4, QImage.Format_RGBA8888)
                else:
                    print(f"{self._log_prefix()} Unexpected image format: {img_array.shape}")
                    return

                pixmap = QPixmap.fromImage(q_image)
                self.setPixmap(pixmap)
            else:
                print(f"{self._log_prefix()} capture_screen_float_buffer returned None!")

        except Exception as e:
            print(f"{self._log_prefix()} Display update error: {e}")

    def update_point_size(self, slider_value):
        """Update point size multiplier from slider value (1-300 -> 0.05x to 15x)."""
        self._current_point_size_multiplier = slider_value / 20.0
        if self.render_option:
            try:
                self.render_option.point_size = self._calculate_point_size()
                self.update_display()
            except Exception as e:
                print(f"Point size update error: {e}")

    def update_normal_size(self, slider_value):
        """Update normal line length from slider value (1-2000 -> 0.001x to 2x)."""
        self._normal_size_multiplier = slider_value / 1000.0
        if self._show_normals and self.line_set is not None:
            try:
                self._rebuild_normal_lines()
                self.vis.update_geometry(self.line_set)
                self.update_display()
            except Exception as e:
                print(f"Normal size update error: {e}")

    def update_normal_color(self, slider_value):
        """Update normal line color from slider value (0-100 -> black to white)."""
        self._normal_color = slider_value / 100.0
        if self._show_normals and self.line_set is not None:
            try:
                self._rebuild_normal_lines()
                self.vis.update_geometry(self.line_set)
                self.update_display()
            except Exception as e:
                print(f"Normal color update error: {e}")

    def update_background_color(self, r, g, b):
        """Update background color and store the value."""
        self._current_background_color = np.array([r, g, b])
        if self.render_option:
            try:
                self.render_option.background_color = self._current_background_color.copy()
                self.update_display()
            except Exception as e:
                print(f"Background color update error: {e}")

    def update_lighting(self, enabled):
        """Update lighting state and store the value."""
        self._lighting_enabled = enabled
        if self.render_option:
            try:
                self.render_option.light_on = self._lighting_enabled
                self.update_display()
            except Exception as e:
                print(f"Lighting update error: {e}")

    def update_normals_display(self, enabled):
        """Toggle normal lines visibility."""
        self._show_normals = enabled
        if self.vis and self.line_set is not None:
            try:
                if enabled and not self._line_set_in_vis:
                    # Add LineSet to visualizer
                    self.vis.add_geometry(self.line_set, reset_bounding_box=False)
                    self._line_set_in_vis = True
                elif not enabled and self._line_set_in_vis:
                    # Remove LineSet from visualizer
                    self.vis.remove_geometry(self.line_set, reset_bounding_box=False)
                    self._line_set_in_vis = False
                self.update_display()
            except Exception as e:
                print(f"Normals display update error: {e}")

    def update_coordinate_frame(self, enabled):
        """Update coordinate frame display state."""
        self._show_coordinate_frame = enabled
        if self.render_option:
            try:
                self.render_option.show_coordinate_frame = self._show_coordinate_frame
                self.update_display()
            except Exception as e:
                print(f"Coordinate frame update error: {e}")

    def update_perspective(self, enabled):
        """Toggle between perspective and orthographic projection."""
        self._perspective_enabled = enabled
        if self.view_control:
            try:
                if enabled:
                    self.view_control.change_field_of_view(step=60)
                else:
                    self.view_control.change_field_of_view(step=-60)
                self.update_display()
            except Exception as e:
                print(f"Perspective update error: {e}")

    def reset_view(self):
        """Reset the camera view."""
        if self.view_control:
            try:
                self._saved_camera_params = None
                self._camera_has_been_set = False
                self.zoom = 1.0
                self._apply_default_view()
                self.update_display()
            except Exception as e:
                print(f"Reset view error: {e}")

    def mousePressEvent(self, event):
        """Handle mouse press for camera interaction."""
        self.last_mouse_pos = (event.x(), event.y())

    def mouseMoveEvent(self, event):
        """Handle mouse move for camera rotation and pan."""
        if not self.last_mouse_pos or not self.view_control:
            self.last_mouse_pos = (event.x(), event.y())
            return

        dx = event.x() - self.last_mouse_pos[0]
        dy = event.y() - self.last_mouse_pos[1]

        try:
            if event.buttons() & Qt.LeftButton:
                # Rotate
                self.view_control.rotate(dx * 2.0, dy * 2.0)
                self._camera_has_been_set = True
                self.update_display()
            elif event.buttons() & Qt.RightButton:
                # Pan
                self.view_control.translate(dx * 0.5, dy * 0.5)
                self._camera_has_been_set = True
                self.update_display()
        except Exception as e:
            print(f"Mouse interaction error: {e}")

        self.last_mouse_pos = (event.x(), event.y())

    def wheelEvent(self, event):
        """Handle mouse wheel for zoom."""
        if self.view_control:
            try:
                delta = event.angleDelta().y()
                if delta != 0:
                    self._camera_has_been_set = True
                    delta = delta / 120
                    factor = delta / 120.0 + 1.0
                    self.zoom *= factor
                    self.view_control.set_zoom(self.zoom)
                    self.update_display()
            except Exception as e:
                print(f"Mouse wheel error: {e}")

    def resizeEvent(self, event):
        """Handle widget resize."""
        super().resizeEvent(event)

        # Guard against recursive resize calls
        if self._resizing:
            return
        self._resizing = True

        new_width = event.size().width()
        new_height = event.size().height()

        if not self.vis or new_width <= 0 or new_height <= 0:
            self._resizing = False
            return

        try:
            print(f"{self._log_prefix()} RESIZE: {new_width}x{new_height}")
            camera_saved = self._save_camera_state()

            # Recreate window with new size
            print(f"{self._log_prefix()} Destroying window...")
            self.vis.destroy_window()
            print(f"{self._log_prefix()} Creating window {new_width}x{new_height}...")
            self.vis.create_window(width=new_width, height=new_height, visible=False)
            print(f"{self._log_prefix()} Window recreated")

            # Get new render/view controls
            self.render_option = self.vis.get_render_option()
            self.view_control = self.vis.get_view_control()
            self._apply_render_settings()

            self._log_gl_context_info("post-resize")

            # Re-add geometries after window recreation
            self.geometry_added = False
            self._line_set_in_vis = False

            if self.point_cloud is not None:
                self.vis.add_geometry(self.point_cloud, reset_bounding_box=True)
                self.geometry_added = True
                print(f"{self._log_prefix()} Geometry re-added")

            if self._show_normals and self.line_set is not None:
                self.vis.add_geometry(self.line_set, reset_bounding_box=False)
                self._line_set_in_vis = True

            # Restore camera if saved, otherwise apply default
            if camera_saved:
                self._restore_camera_state()
            else:
                self._apply_default_view()

            self.update_display()

        except Exception as e:
            print(f"{self._log_prefix()} Resize error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._resizing = False

    def closeEvent(self, event):
        """Clean up Open3D visualizer on close."""
        if self.vis:
            try:
                self.vis.destroy_window()
            except Exception:
                pass
        event.accept()


class MainWindow(QMainWindow):
    """Main application window for XYZSC array visualization with 2x2 grid."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Open3D XYZSC Array Viewer - Qt Integration (V3.5.2)")
        self.setGeometry(100, 100, 1600, 1000)

        # Per-viewport data storage (different data per viewport in production)
        self.xyzsc_lists = [[] for _ in range(NUM_VIEWPORTS)]

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        # Create 2x2 grid of viewport widgets
        grid_widget = QWidget()
        grid_layout = QGridLayout()
        grid_layout.setSpacing(2)
        grid_widget.setLayout(grid_layout)

        self.viewport_widgets = []
        for i in range(NUM_VIEWPORTS):
            widget = Open3DVisualizationWidget(widget_idx=i)
            self.viewport_widgets.append(widget)
            row, col = i // 2, i % 2
            grid_layout.addWidget(widget, row, col)

        # Equal sizing for all viewports
        grid_layout.setRowStretch(0, 1)
        grid_layout.setRowStretch(1, 1)
        grid_layout.setColumnStretch(0, 1)
        grid_layout.setColumnStretch(1, 1)

        control_panel = self.create_control_panel()

        main_layout.addWidget(grid_widget, 3)
        main_layout.addWidget(control_panel, 1)

    def create_control_panel(self):
        """Create the control panel with sliders and buttons."""
        panel = QWidget()
        panel.setMaximumWidth(350)
        layout = QVBoxLayout()
        panel.setLayout(layout)

        # Title
        title = QLabel("XYZSC Array Controls (V3.5.2)")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-weight: bold; font-size: 16px; padding: 10px;")
        layout.addWidget(title)

        # Array Navigation Controls
        array_group = QGroupBox("Array Navigation")
        array_layout = QVBoxLayout()
        array_group.setLayout(array_layout)

        array_layout.addWidget(QLabel("Array Index:"))
        self.array_slider = QSlider(Qt.Horizontal)
        self.array_slider.setRange(0, 0)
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
        pc_layout.addWidget(QLabel("Point Size Multiplier:"))
        self.point_size_slider = QSlider(Qt.Horizontal)
        self.point_size_slider.setRange(POINT_SIZE_SLIDER_MIN, POINT_SIZE_SLIDER_MAX)
        self.point_size_slider.setValue(POINT_SIZE_SLIDER_DEFAULT)
        self.point_size_slider.valueChanged.connect(self.on_point_size_changed)
        pc_layout.addWidget(self.point_size_slider)

        self.point_size_label = QLabel(f"{POINT_SIZE_SLIDER_DEFAULT / 20:.2f}x")
        pc_layout.addWidget(self.point_size_label)

        # Normal size slider (0.001x to 2x)
        pc_layout.addWidget(QLabel("Normal Size:"))
        self.normal_size_slider = QSlider(Qt.Horizontal)
        self.normal_size_slider.setRange(NORMAL_SIZE_SLIDER_MIN, NORMAL_SIZE_SLIDER_MAX)
        self.normal_size_slider.setValue(NORMAL_SIZE_SLIDER_DEFAULT)
        self.normal_size_slider.valueChanged.connect(self.on_normal_size_changed)
        pc_layout.addWidget(self.normal_size_slider)

        self.normal_size_label = QLabel(f"{NORMAL_SIZE_SLIDER_DEFAULT / 1000:.3f}x")
        pc_layout.addWidget(self.normal_size_label)

        # Normal color slider (black to white)
        pc_layout.addWidget(QLabel("Normal Color:"))
        self.normal_color_slider = QSlider(Qt.Horizontal)
        self.normal_color_slider.setRange(NORMAL_COLOR_SLIDER_MIN, NORMAL_COLOR_SLIDER_MAX)
        self.normal_color_slider.setValue(NORMAL_COLOR_SLIDER_DEFAULT)
        self.normal_color_slider.valueChanged.connect(self.on_normal_color_changed)
        pc_layout.addWidget(self.normal_color_slider)

        self.normal_color_label = QLabel("Black")
        pc_layout.addWidget(self.normal_color_label)

        # Show normals checkbox
        self.show_normals_cb = QCheckBox("Show Normals")
        self.show_normals_cb.setChecked(False)
        self.show_normals_cb.stateChanged.connect(self.on_show_normals_changed)
        pc_layout.addWidget(self.show_normals_cb)

        # Show coordinate frame checkbox
        self.show_coord_frame_cb = QCheckBox("Show Coordinate Frame")
        self.show_coord_frame_cb.setChecked(False)
        self.show_coord_frame_cb.stateChanged.connect(self.on_show_coord_frame_changed)
        pc_layout.addWidget(self.show_coord_frame_cb)

        # Perspective checkbox
        self.perspective_cb = QCheckBox("Perspective")
        self.perspective_cb.setChecked(True)
        self.perspective_cb.stateChanged.connect(self.on_perspective_changed)
        pc_layout.addWidget(self.perspective_cb)

        # Light checkbox
        self.light_cb = QCheckBox("Enable Lighting")
        self.light_cb.setChecked(False)
        self.light_cb.stateChanged.connect(self.on_light_changed)
        pc_layout.addWidget(self.light_cb)

        layout.addWidget(pc_group)

        # Background Color Controls
        bg_group = QGroupBox("Background")
        bg_layout = QVBoxLayout()
        bg_group.setLayout(bg_layout)

        # RGB sliders - match DEFAULT_BACKGROUND values
        for color, initial in [("Red", DEFAULT_BACKGROUND[0]),
                               ("Green", DEFAULT_BACKGROUND[1]),
                               ("Blue", DEFAULT_BACKGROUND[2])]:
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
        layout.addStretch()

        # Animation timer
        from PyQt5.QtCore import QTimer
        self.animation_timer = QTimer()
        self.animation_timer.timeout.connect(self.advance_array)

        return panel

    def update_array_controls(self):
        """Update array control widgets based on current data."""
        # Use first viewport's data length for slider range (all synced)
        if self.xyzsc_lists[0]:
            max_idx = len(self.xyzsc_lists[0]) - 1
            self.array_slider.setRange(0, max_idx)
            self.array_label.setText(f"Array: 0/{max_idx}")
        else:
            self.array_slider.setRange(0, 0)
            self.array_label.setText("Array: 0/0")

    def on_array_changed(self, value):
        """Handle array index slider change - syncs all viewports."""
        for i, widget in enumerate(self.viewport_widgets):
            if self.xyzsc_lists[i]:
                widget.set_array_index(value)
        if self.xyzsc_lists[0]:
            self.array_label.setText(f"Array: {value}/{len(self.xyzsc_lists[0])-1}")

    def on_point_size_changed(self, value):
        """Handle point size slider change - applies to all viewports."""
        multiplier = value / 20.0
        self.point_size_label.setText(f"{multiplier:.2f}x")
        for widget in self.viewport_widgets:
            widget.update_point_size(value)

    def on_normal_size_changed(self, value):
        """Handle normal size slider change - applies to all viewports."""
        multiplier = value / 1000.0
        self.normal_size_label.setText(f"{multiplier:.3f}x")
        for widget in self.viewport_widgets:
            widget.update_normal_size(value)

    def on_normal_color_changed(self, value):
        """Handle normal color slider change - applies to all viewports."""
        if value == 0:
            label = "Black"
        elif value == 100:
            label = "White"
        else:
            label = f"{value}%"
        self.normal_color_label.setText(label)
        for widget in self.viewport_widgets:
            widget.update_normal_color(value)

    def on_show_coord_frame_changed(self, state):
        """Handle coordinate frame checkbox change - applies to all viewports."""
        enabled = state == Qt.Checked
        for widget in self.viewport_widgets:
            widget.update_coordinate_frame(enabled)

    def on_perspective_changed(self, state):
        """Handle perspective checkbox change - applies to all viewports."""
        enabled = state == Qt.Checked
        for widget in self.viewport_widgets:
            widget.update_perspective(enabled)

    def on_show_normals_changed(self, state):
        """Handle show normals checkbox change - applies to all viewports."""
        enabled = state == Qt.Checked
        for widget in self.viewport_widgets:
            widget.update_normals_display(enabled)

    def on_light_changed(self, state):
        """Handle light checkbox change - applies to all viewports."""
        enabled = state == Qt.Checked
        for widget in self.viewport_widgets:
            widget.update_lighting(enabled)

    def on_background_color_changed(self):
        """Handle background color change - applies to all viewports."""
        r = self.red_slider.value() / 100.0
        g = self.green_slider.value() / 100.0
        b = self.blue_slider.value() / 100.0
        for widget in self.viewport_widgets:
            widget.update_background_color(r, g, b)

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
        if self.xyzsc_lists[0]:
            current = self.array_slider.value()
            next_idx = (current + 1) % len(self.xyzsc_lists[0])
            self.array_slider.setValue(next_idx)

    def reset_view(self):
        """Reset the view to default - applies to all viewports."""
        for widget in self.viewport_widgets:
            widget.reset_view()

    def generate_test_data(self):
        """Generate test data - same data for all viewports (for testing)."""
        print("Generating test data...")

        n = N_POINTS
        xyz = np.random.rand(n, 3) * 10
        s = np.random.rand(n, 1) * 0.5 + 0.1
        s *= 0.1
        c = np.random.randint(0, 0xFFFFFF, size=(n, 1))

        xyzsc_list = []
        n_r = 15
        for phi in np.linspace(0, 2*np.pi*n_r, 90*n_r):
            rot = np.array([[np.cos(phi), -np.sin(phi), 0],
                            [np.sin(phi),  np.cos(phi), 0],
                            [0,            0,           1]])
            xyz_rot = xyz @ rot.T
            arr = np.hstack((xyz_rot, s, c))
            xyzsc_list.append(arr)

        # Load same data into all viewports (for testing)
        for i in range(NUM_VIEWPORTS):
            self.xyzsc_lists[i] = xyzsc_list
            self.viewport_widgets[i].set_xyzsc_data(xyzsc_list)

        self.update_array_controls()
        print(f"[OK] Generated {len(xyzsc_list)} arrays with {n} points each for {NUM_VIEWPORTS} viewports")

    def closeEvent(self, event):
        """Handle window close event."""
        self.animation_timer.stop()
        event.accept()


def vis_app(xyzsc_lists):
    """Main app function to visualize arrays of xyzsc using Qt GUI with embedded Open3D.

    Args:
        xyzsc_lists: Either a single list of xyzsc arrays (loaded into all viewports),
                     or a list of 4 lists (one per viewport).
    """
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()

    # Load data after window is shown and sized
    if xyzsc_lists:
        # Check if it's a list of lists (per-viewport) or single list (shared)
        if isinstance(xyzsc_lists[0], list):
            # Per-viewport data
            for i, data in enumerate(xyzsc_lists[:NUM_VIEWPORTS]):
                window.xyzsc_lists[i] = data
                window.viewport_widgets[i].set_xyzsc_data(data)
        else:
            # Single list - load into all viewports
            for i in range(NUM_VIEWPORTS):
                window.xyzsc_lists[i] = xyzsc_lists
                window.viewport_widgets[i].set_xyzsc_data(xyzsc_lists)
        window.update_array_controls()

    print("[OK] Qt application started successfully!")
    print("Controls:")
    print("- Left-drag: Rotate (independent per viewport)")
    print("- Right-drag: Pan (independent per viewport)")
    print("- Wheel: Zoom (independent per viewport)")
    print("- Slider: Syncs array index across all viewports")

    sys.exit(app.exec_())


def test_dependencies():
    """Test if all required dependencies are available."""
    missing = []

    try:
        import PyQt5
        print("[OK] PyQt5 available")
    except ImportError:
        missing.append("PyQt5")

    try:
        import open3d
        print(f"[OK] Open3D available (version: {open3d.__version__})")
    except ImportError:
        missing.append("open3d")

    if missing:
        print(f"\n[FAIL] Missing dependencies: {', '.join(missing)}")
        return False

    return True


def main():
    """Test dummy data visualization."""
    print("Open3D XYZSC Array Viewer v3.5.2")
    print("=" * 60)

    if not test_dependencies():
        return

    print("\nStarting with empty viewports...")
    print("Click 'Generate Test Data' to populate all viewports")

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()

    print("[OK] Qt application started successfully!")
    print("Controls:")
    print("- Left-drag: Rotate (independent per viewport)")
    print("- Right-drag: Pan (independent per viewport)")
    print("- Wheel: Zoom (independent per viewport)")
    print("- Slider: Syncs array index across all viewports")

    sys.exit(app.exec_())


if __name__ == "__main__":
    print("Open3D version:", o3d.__version__)
    print("vis_v3.5.2: 2x2 grid with independent viewports")
    main()
