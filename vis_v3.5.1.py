"""
Visualize multiple arrays of n-D scatter plot using Qt GUI with embedded Open3D visualization.

First version: 2026-02-14 by Dr. Mykhailo Vladymyrov (MV), DSL, UniBe 2026
It was initially vibecoded, then rewritten, fixed, debugged and improved by MV.
In vibecoding GCP and CC were used as helpers.

v3.1: Code review improvements - bug fixes, code cleanup, pan support, UI consistency
v3.2: Separate point cloud and normal visualization with independent size controls
v3.3: Performance optimization - use update_geometry() instead of clear/add cycle
v3.4: Fix startup visibility and resize issues
v3.5: 2x2 grid of synchronized viewports with single shared visualizer
"""

import sys

import numpy as np
import open3d as o3d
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
    """Convert color column to Nx3 RGB float array."""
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
    else:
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
    """Create LineSet for normal visualization."""
    line_set = o3d.geometry.LineSet()
    n = len(points)

    start_points = np.asarray(points, dtype=np.float64)
    end_points = start_points + np.asarray(normals, dtype=np.float64) * scale

    all_points = np.vstack([start_points, end_points])
    lines = [[i, i + n] for i in range(n)]

    line_set.points = o3d.utility.Vector3dVector(all_points)
    line_set.lines = o3d.utility.Vector2iVector(lines)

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

    colors = np.full((n, 3), color, dtype=np.float64)
    line_set.colors = o3d.utility.Vector3dVector(colors)


class SharedVisualizerManager:
    """Manages a single Open3D visualizer for multiple viewports."""

    def __init__(self, num_viewports=NUM_VIEWPORTS):
        self.num_viewports = num_viewports
        self.vis = None
        self.render_option = None
        self.view_control = None

        # Per-viewport data
        self.point_clouds = [None] * num_viewports
        self.line_sets = [None] * num_viewports
        self.xyzsc_lists = [[] for _ in range(num_viewports)]
        self.current_indices = [0] * num_viewports
        self._current_normals = [None] * num_viewports

        # Track which geometries are currently in the visualizer
        self._pc_in_vis = [False] * num_viewports
        self._ls_in_vis = [False] * num_viewports

        # Shared settings
        self._current_point_size_multiplier = DEFAULT_POINT_SIZE_MULTIPLIER
        self._current_background_color = DEFAULT_BACKGROUND.copy()
        self._show_coordinate_frame = False
        self._lighting_enabled = False
        self._show_normals = False
        self._normal_size_multiplier = DEFAULT_NORMAL_SIZE_MULTIPLIER
        self._normal_color = DEFAULT_NORMAL_COLOR
        self._perspective_enabled = True

        # Window size
        self._width = 400
        self._height = 300

        self._initialize_visualizer()

    def _initialize_visualizer(self):
        """Initialize the shared Open3D visualizer."""
        try:
            self.vis = o3d.visualization.Visualizer()
            self.vis.create_window(width=self._width, height=self._height, visible=False)
            self.render_option = self.vis.get_render_option()
            self.view_control = self.vis.get_view_control()
            self._apply_render_settings()
            print("[OK] Shared Open3D visualizer initialized")
        except Exception as e:
            print(f"[FAIL] Failed to initialize visualizer: {e}")

    def _apply_render_settings(self):
        """Apply render settings."""
        if self.render_option:
            self.render_option.background_color = self._current_background_color.copy()
            self.render_option.point_size = self._get_point_size()
            self.render_option.show_coordinate_frame = self._show_coordinate_frame
            self.render_option.light_on = self._lighting_enabled
            self.render_option.point_show_normal = False

    def _get_point_size(self):
        """Calculate point size."""
        return 5.0 * self._current_point_size_multiplier

    def _apply_default_view(self):
        """Apply default camera view."""
        if self.view_control:
            self.view_control.set_front([0, 0, -1])
            self.view_control.set_lookat([0, 0, 0])
            self.view_control.set_up([0, 1, 0])
            self.view_control.set_zoom(0.8)

    def resize(self, width, height):
        """Resize the visualizer window."""
        if width <= 0 or height <= 0:
            return
        if width == self._width and height == self._height:
            return

        self._width = width
        self._height = height

        try:
            # Remove all geometries first
            self._remove_all_geometries()

            self.vis.destroy_window()
            self.vis.create_window(width=width, height=height, visible=False)

            self.render_option = self.vis.get_render_option()
            self.view_control = self.vis.get_view_control()
            self._apply_render_settings()
            self._apply_default_view()

        except Exception as e:
            print(f"Resize error: {e}")

    def _remove_all_geometries(self):
        """Remove all geometries from visualizer."""
        for i in range(self.num_viewports):
            if self._pc_in_vis[i] and self.point_clouds[i] is not None:
                try:
                    self.vis.remove_geometry(self.point_clouds[i], reset_bounding_box=False)
                except Exception:
                    pass
                self._pc_in_vis[i] = False

            if self._ls_in_vis[i] and self.line_sets[i] is not None:
                try:
                    self.vis.remove_geometry(self.line_sets[i], reset_bounding_box=False)
                except Exception:
                    pass
                self._ls_in_vis[i] = False

    def set_data(self, viewport_idx, xyzsc_list):
        """Set data for a specific viewport."""
        if viewport_idx < 0 or viewport_idx >= self.num_viewports:
            return

        self.xyzsc_lists[viewport_idx] = xyzsc_list
        self.current_indices[viewport_idx] = 0
        self.point_clouds[viewport_idx] = None
        self.line_sets[viewport_idx] = None
        self._pc_in_vis[viewport_idx] = False
        self._ls_in_vis[viewport_idx] = False

        if xyzsc_list:
            self._update_viewport_geometry(viewport_idx)

    def set_array_index(self, viewport_idx, idx):
        """Set current array index for a viewport."""
        if viewport_idx < 0 or viewport_idx >= self.num_viewports:
            return
        xyzsc_list = self.xyzsc_lists[viewport_idx]
        if xyzsc_list and 0 <= idx < len(xyzsc_list):
            self.current_indices[viewport_idx] = idx
            self._update_viewport_geometry(viewport_idx)

    def _update_viewport_geometry(self, viewport_idx):
        """Update geometry for a specific viewport."""
        xyzsc_list = self.xyzsc_lists[viewport_idx]
        if not xyzsc_list:
            return

        idx = self.current_indices[viewport_idx]
        current_arr = xyzsc_list[idx]
        xyz = current_arr[:, :3]
        normals = -xyz
        self._current_normals[viewport_idx] = normals

        # Update or create point cloud
        if self.point_clouds[viewport_idx] is None:
            self.point_clouds[viewport_idx] = create_pointcloud(current_arr)
        else:
            update_pointcloud(self.point_clouds[viewport_idx], current_arr)

        # Update or create line set
        if self.line_sets[viewport_idx] is None:
            self.line_sets[viewport_idx] = create_normal_lines(
                xyz, normals, self._normal_size_multiplier, self._normal_color
            )
        else:
            update_normal_lines(
                self.line_sets[viewport_idx], xyz, normals,
                self._normal_size_multiplier, self._normal_color
            )

    def render_viewport(self, viewport_idx):
        """Render a specific viewport and return the image."""
        if not self.vis:
            return None

        # Remove all geometries
        self._remove_all_geometries()

        # Add only this viewport's geometries
        pc = self.point_clouds[viewport_idx]
        ls = self.line_sets[viewport_idx]

        if pc is not None:
            self.vis.add_geometry(pc, reset_bounding_box=True)
            self._pc_in_vis[viewport_idx] = True

        if self._show_normals and ls is not None:
            self.vis.add_geometry(ls, reset_bounding_box=False)
            self._ls_in_vis[viewport_idx] = True

        # Apply settings and render
        if self.render_option:
            self.render_option.point_size = self._get_point_size()

        self._apply_default_view()
        self.vis.poll_events()
        self.vis.update_renderer()

        # Capture image
        image = self.vis.capture_screen_float_buffer(do_render=True)
        if image is None:
            return None

        img_array = np.asarray(image)
        if img_array.dtype != np.uint8:
            img_array = (img_array * 255).astype(np.uint8)
        img_array = np.ascontiguousarray(img_array)

        return img_array

    # Settings update methods
    def update_point_size(self, slider_value):
        self._current_point_size_multiplier = slider_value / 20.0

    def update_normal_size(self, slider_value):
        self._normal_size_multiplier = slider_value / 1000.0
        # Rebuild all line sets
        for i in range(self.num_viewports):
            if self.line_sets[i] is not None and self._current_normals[i] is not None:
                xyz = np.asarray(self.point_clouds[i].points) if self.point_clouds[i] else None
                if xyz is not None:
                    update_normal_lines(
                        self.line_sets[i], xyz, self._current_normals[i],
                        self._normal_size_multiplier, self._normal_color
                    )

    def update_normal_color(self, slider_value):
        self._normal_color = slider_value / 100.0
        for i in range(self.num_viewports):
            if self.line_sets[i] is not None and self._current_normals[i] is not None:
                xyz = np.asarray(self.point_clouds[i].points) if self.point_clouds[i] else None
                if xyz is not None:
                    update_normal_lines(
                        self.line_sets[i], xyz, self._current_normals[i],
                        self._normal_size_multiplier, self._normal_color
                    )

    def update_background_color(self, r, g, b):
        self._current_background_color = np.array([r, g, b])
        if self.render_option:
            self.render_option.background_color = self._current_background_color.copy()

    def update_lighting(self, enabled):
        self._lighting_enabled = enabled
        if self.render_option:
            self.render_option.light_on = enabled

    def update_normals_display(self, enabled):
        self._show_normals = enabled

    def update_coordinate_frame(self, enabled):
        self._show_coordinate_frame = enabled
        if self.render_option:
            self.render_option.show_coordinate_frame = enabled

    def update_perspective(self, enabled):
        self._perspective_enabled = enabled

    def destroy(self):
        """Clean up the visualizer."""
        if self.vis:
            try:
                self.vis.destroy_window()
            except Exception:
                pass


class ViewportWidget(QImageLabel):
    """Simple widget that displays rendered images from the shared visualizer."""

    def __init__(self, viewport_idx, manager, parent=None):
        super().__init__(parent)
        self.viewport_idx = viewport_idx
        self.manager = manager

        self.setMinimumSize(200, 150)
        self.setStyleSheet("border: 1px solid gray;")
        self.setAlignment(Qt.AlignCenter)
        self.setScaledContents(True)

        # Mouse interaction state
        self.last_mouse_pos = None
        self.setMouseTracking(True)

    def update_display(self):
        """Render this viewport and update the display."""
        if self.manager is None:
            return

        # Resize manager if needed
        w, h = self.width(), self.height()
        if w > 0 and h > 0:
            self.manager.resize(w, h)

        # Render and display
        img_array = self.manager.render_viewport(self.viewport_idx)
        if img_array is not None:
            height, width = img_array.shape[:2]
            if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                q_image = QImage(img_array.data, width, height, width * 3, QImage.Format_RGB888)
            elif len(img_array.shape) == 3 and img_array.shape[2] == 4:
                q_image = QImage(img_array.data, width, height, width * 4, QImage.Format_RGBA8888)
            else:
                return
            pixmap = QPixmap.fromImage(q_image)
            self.setPixmap(pixmap)

    def mousePressEvent(self, event):
        self.last_mouse_pos = (event.x(), event.y())

    def mouseMoveEvent(self, event):
        # Camera control could be added here in the future
        self.last_mouse_pos = (event.x(), event.y())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Trigger redraw on resize
        self.update_display()


class MainWindow(QMainWindow):
    """Main application window for XYZSC array visualization with 2x2 grid."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Open3D XYZSC Array Viewer - Qt Integration (V3.5)")
        self.setGeometry(100, 100, 1600, 1000)

        # Create shared visualizer manager
        self.manager = SharedVisualizerManager(NUM_VIEWPORTS)

        # Data storage (one list per viewport, or shared)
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
            row, col = i // 2, i % 2
            widget = ViewportWidget(i, self.manager)
            self.viewport_widgets.append(widget)
            grid_layout.addWidget(widget, row, col)

        # Equal sizing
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
        title = QLabel("XYZSC Array Controls (V3.5)")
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

        pc_layout.addWidget(QLabel("Point Size Multiplier:"))
        self.point_size_slider = QSlider(Qt.Horizontal)
        self.point_size_slider.setRange(POINT_SIZE_SLIDER_MIN, POINT_SIZE_SLIDER_MAX)
        self.point_size_slider.setValue(POINT_SIZE_SLIDER_DEFAULT)
        self.point_size_slider.valueChanged.connect(self.on_point_size_changed)
        pc_layout.addWidget(self.point_size_slider)

        self.point_size_label = QLabel(f"{POINT_SIZE_SLIDER_DEFAULT / 20:.2f}x")
        pc_layout.addWidget(self.point_size_label)

        pc_layout.addWidget(QLabel("Normal Size:"))
        self.normal_size_slider = QSlider(Qt.Horizontal)
        self.normal_size_slider.setRange(NORMAL_SIZE_SLIDER_MIN, NORMAL_SIZE_SLIDER_MAX)
        self.normal_size_slider.setValue(NORMAL_SIZE_SLIDER_DEFAULT)
        self.normal_size_slider.valueChanged.connect(self.on_normal_size_changed)
        pc_layout.addWidget(self.normal_size_slider)

        self.normal_size_label = QLabel(f"{NORMAL_SIZE_SLIDER_DEFAULT / 1000:.3f}x")
        pc_layout.addWidget(self.normal_size_label)

        pc_layout.addWidget(QLabel("Normal Color:"))
        self.normal_color_slider = QSlider(Qt.Horizontal)
        self.normal_color_slider.setRange(NORMAL_COLOR_SLIDER_MIN, NORMAL_COLOR_SLIDER_MAX)
        self.normal_color_slider.setValue(NORMAL_COLOR_SLIDER_DEFAULT)
        self.normal_color_slider.valueChanged.connect(self.on_normal_color_changed)
        pc_layout.addWidget(self.normal_color_slider)

        self.normal_color_label = QLabel("Black")
        pc_layout.addWidget(self.normal_color_label)

        self.show_normals_cb = QCheckBox("Show Normals")
        self.show_normals_cb.setChecked(False)
        self.show_normals_cb.stateChanged.connect(self.on_show_normals_changed)
        pc_layout.addWidget(self.show_normals_cb)

        self.show_coord_frame_cb = QCheckBox("Show Coordinate Frame")
        self.show_coord_frame_cb.setChecked(False)
        self.show_coord_frame_cb.stateChanged.connect(self.on_show_coord_frame_changed)
        pc_layout.addWidget(self.show_coord_frame_cb)

        self.light_cb = QCheckBox("Enable Lighting")
        self.light_cb.setChecked(False)
        self.light_cb.stateChanged.connect(self.on_light_changed)
        pc_layout.addWidget(self.light_cb)

        layout.addWidget(pc_group)

        # Background Color Controls
        bg_group = QGroupBox("Background")
        bg_layout = QVBoxLayout()
        bg_group.setLayout(bg_layout)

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

    def update_all_displays(self):
        """Update all viewport displays."""
        for widget in self.viewport_widgets:
            widget.update_display()

    def update_array_controls(self):
        """Update array control widgets based on current data."""
        # Use first viewport's data for slider range
        if self.xyzsc_lists[0]:
            max_idx = len(self.xyzsc_lists[0]) - 1
            self.array_slider.setRange(0, max_idx)
            self.array_label.setText(f"Array: 0/{max_idx}")
        else:
            self.array_slider.setRange(0, 0)
            self.array_label.setText("Array: 0/0")

    def on_array_changed(self, value):
        """Handle array index slider change."""
        for i in range(NUM_VIEWPORTS):
            if self.xyzsc_lists[i]:
                self.manager.set_array_index(i, value)
        if self.xyzsc_lists[0]:
            self.array_label.setText(f"Array: {value}/{len(self.xyzsc_lists[0])-1}")
        self.update_all_displays()

    def on_point_size_changed(self, value):
        multiplier = value / 20.0
        self.point_size_label.setText(f"{multiplier:.2f}x")
        self.manager.update_point_size(value)
        self.update_all_displays()

    def on_normal_size_changed(self, value):
        multiplier = value / 1000.0
        self.normal_size_label.setText(f"{multiplier:.3f}x")
        self.manager.update_normal_size(value)
        self.update_all_displays()

    def on_normal_color_changed(self, value):
        if value == 0:
            label = "Black"
        elif value == 100:
            label = "White"
        else:
            label = f"{value}%"
        self.normal_color_label.setText(label)
        self.manager.update_normal_color(value)
        self.update_all_displays()

    def on_show_coord_frame_changed(self, state):
        enabled = state == Qt.Checked
        self.manager.update_coordinate_frame(enabled)
        self.update_all_displays()

    def on_show_normals_changed(self, state):
        enabled = state == Qt.Checked
        self.manager.update_normals_display(enabled)
        self.update_all_displays()

    def on_light_changed(self, state):
        enabled = state == Qt.Checked
        self.manager.update_lighting(enabled)
        self.update_all_displays()

    def on_background_color_changed(self):
        r = self.red_slider.value() / 100.0
        g = self.green_slider.value() / 100.0
        b = self.blue_slider.value() / 100.0
        self.manager.update_background_color(r, g, b)
        self.update_all_displays()

    def on_auto_play_changed(self, state):
        if state == Qt.Checked:
            fps = self.speed_slider.value()
            interval = int(1000 / fps)
            self.animation_timer.start(interval)
        else:
            self.animation_timer.stop()

    def on_speed_changed(self, value):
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
        """Reset the view to default."""
        self.update_all_displays()

    def generate_test_data(self):
        """Generate test data for all viewports."""
        print("Generating test data...")

        n = N_POINTS

        # Generate different data for each viewport (different random seeds)
        for vp in range(NUM_VIEWPORTS):
            np.random.seed(vp * 42)  # Different seed per viewport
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

            self.xyzsc_lists[vp] = xyzsc_list
            self.manager.set_data(vp, xyzsc_list)

        self.update_array_controls()
        self.update_all_displays()
        print(f"[OK] Generated test data for {NUM_VIEWPORTS} viewports")

    def closeEvent(self, event):
        """Handle window close event."""
        self.animation_timer.stop()
        self.manager.destroy()
        event.accept()


def vis_app(xyzsc_list):
    """Main app function to visualize arrays of xyzsc using Qt GUI with embedded Open3D."""
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()

    # Load same data into all viewports
    if xyzsc_list:
        for i in range(NUM_VIEWPORTS):
            window.xyzsc_lists[i] = xyzsc_list
            window.manager.set_data(i, xyzsc_list)
        window.update_array_controls()
        window.update_all_displays()

    print("[OK] Qt application started successfully!")
    print("Controls:")
    print("- 2x2 grid shows 4 synchronized viewports")
    print("- Generate Test Data creates different data per viewport")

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
    print("Open3D XYZSC Array Viewer v3.5")
    print("=" * 60)

    if not test_dependencies():
        return

    print("\nStarting with empty viewports...")
    print("Click 'Generate Test Data' to populate all viewports")

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()

    print("[OK] Qt application started successfully!")
    sys.exit(app.exec_())


if __name__ == "__main__":
    print("Open3D version:", o3d.__version__)
    main()
