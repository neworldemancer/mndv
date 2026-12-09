"""Control panel construction (tabs, sliders, buttons)"""


from PyQt6.QtWidgets import (QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton,
                             QSlider, QGroupBox, QCheckBox, QComboBox, QTabWidget,
                             QLineEdit, QSizePolicy, QScrollArea)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIntValidator

import mndv_data as nd_data

from mndv_widgets import SliderWidget

# Import centralized constants
from mndv_constants import (
    DEFAULT_BACKGROUND,
    POINT_SIZE_SLIDER, FIELD_SCALE_SLIDER, FIELD_COLOR_SLIDER, FIELD_LINE_WIDTH_SLIDER,
    PARALLAX_SLIDER,
    CHARGE_SLIDER_MIN, CHARGE_SLIDER_MAX,
)

from mndv_host.common import (N_POINTS)


class PanelMixin:
    """Control panel construction (tabs, sliders, buttons) — mixed into mndv.MainWindow (shares its state via self)."""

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

        self.status_label = QLabel(f"Clients: 0/{self.num_clients + len(self.display_processes)}")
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
        self.color_mode_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        color_row.addWidget(self.color_mode_combo, 1)
        pc_layout.addLayout(color_row)

        # Point modifier selector
        modifier_row = QHBoxLayout()
        modifier_row.addWidget(QLabel("Modifier:"))
        self.point_modifier_combo = QComboBox()
        self.point_modifier_combo.addItems(['none', 'sub_layer0', 'swap'])
        self.point_modifier_combo.currentIndexChanged.connect(self._on_point_modifier_changed)
        self.point_modifier_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        modifier_row.addWidget(self.point_modifier_combo, 1)
        pc_layout.addLayout(modifier_row)

        # Normalization selector
        norm_row = QHBoxLayout()
        norm_row.addWidget(QLabel("Norm:"))
        self.norm_mode_combo = QComboBox()
        self.norm_mode_combo.addItems(nd_data.get_available_norms())
        self.norm_mode_combo.setCurrentText('cube')
        self.norm_mode_combo.currentIndexChanged.connect(self._on_norm_mode_changed)
        self.norm_mode_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        norm_row.addWidget(self.norm_mode_combo, 1)
        pc_layout.addLayout(norm_row)

        self.point_size_widget = SliderWidget(POINT_SIZE_SLIDER)
        self.point_size_widget.value_changed.connect(self._on_point_size_changed)
        pc_layout.addWidget(self.point_size_widget)

        tab1_layout.addWidget(pc_group)

        # Fields
        field_group = QGroupBox("Vector Field")
        field_layout = QVBoxLayout()
        field_group.setLayout(field_layout)

        self.show_field_checkbox = QCheckBox("Show Field")
        self.show_field_checkbox.setChecked(False)
        self.show_field_checkbox.stateChanged.connect(self._on_show_field_changed)
        field_layout.addWidget(self.show_field_checkbox)

        # Field modifier selector — names match the keys in client's field_dict
        field_mod_row = QHBoxLayout()
        field_mod_row.addWidget(QLabel("Field:"))
        self.field_modifier_combo = QComboBox()
        self.field_modifier_combo.addItems(['force', 'force_max1', 'link_layers', 'link_sequence'])
        self.field_modifier_combo.currentIndexChanged.connect(self._on_field_modifier_changed)
        self.field_modifier_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        field_mod_row.addWidget(self.field_modifier_combo, 1)
        field_layout.addLayout(field_mod_row)

        self.field_scale_widget = SliderWidget(FIELD_SCALE_SLIDER)
        self.field_scale_widget.value_changed.connect(self._on_field_scale_changed)
        field_layout.addWidget(self.field_scale_widget)

        self.field_color_widget = SliderWidget(FIELD_COLOR_SLIDER)
        self.field_color_widget.value_changed.connect(self._on_field_color_changed)
        field_layout.addWidget(self.field_color_widget)

        self.field_line_width_widget = SliderWidget(FIELD_LINE_WIDTH_SLIDER)
        self.field_line_width_widget.value_changed.connect(self._on_field_line_width_changed)
        field_layout.addWidget(self.field_line_width_widget)

        # Stereo parallax — enabled only when a 1-head dataset is loaded as 2 views.
        self.parallax_widget = SliderWidget(PARALLAX_SLIDER)
        self.parallax_widget.value_changed.connect(self._on_parallax_changed)
        self.parallax_widget.setEnabled(False)
        field_layout.addWidget(self.parallax_widget)

        tab1_layout.addWidget(field_group)

        # Animation Controls
        anim_group = QGroupBox("Animation")
        anim_layout = QVBoxLayout()
        anim_group.setLayout(anim_layout)

        self.auto_play_checkbox = QCheckBox("Auto Play")
        self.auto_play_checkbox.stateChanged.connect(self._on_auto_play_changed)
        anim_layout.addWidget(self.auto_play_checkbox)

        self.auto_fps_checkbox = QCheckBox("Auto FPS")
        self.auto_fps_checkbox.stateChanged.connect(self._on_auto_fps_changed)
        anim_layout.addWidget(self.auto_fps_checkbox)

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
        self.perspective_checkbox.setChecked(False)
        self.perspective_checkbox.stateChanged.connect(self._on_perspective_changed)
        camera_layout.addWidget(self.perspective_checkbox)

        self.sync_scale_checkbox = QCheckBox("Synchronize scale")
        self.sync_scale_checkbox.setChecked(True)
        camera_layout.addWidget(self.sync_scale_checkbox)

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
        self.heads_input = QLineEdit(str(max(self.num_clients, 2)))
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
        self.n_rot_input = QLineEdit("10")
        self.n_rot_input.setValidator(QIntValidator(1, 100))
        self.n_rot_input.setFixedWidth(30)
        row2.addWidget(self.n_rot_input)
        row2.addWidget(QLabel("Steps:"))
        self.n_steps_input = QLineEdit("180")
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

        # Generate Examples button — builds the canonical datatour example
        # datasets for the current Dims x Heads (layers / rotation field / charge).
        gen_examples_btn = QPushButton("Generate Examples")
        gen_examples_btn.clicked.connect(self._generate_examples)
        actions_layout.addWidget(gen_examples_btn)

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

        # === TAB 4: Filter ===
        tab4 = QWidget()
        tab4_layout = QVBoxLayout()
        tab4.setLayout(tab4_layout)

        # Charge percentile range filter (per head, log-tail axis)
        charge_group = QGroupBox("Charge percentile (per head)")
        charge_layout = QVBoxLayout()
        charge_group.setLayout(charge_layout)

        self._charge_abs_checkbox = QCheckBox("Range over |q| (magnitude)")
        self._charge_abs_checkbox.setChecked(False)
        self._charge_abs_checkbox.toggled.connect(self._on_charge_abs_toggled)
        charge_layout.addWidget(self._charge_abs_checkbox)

        from_row = QHBoxLayout()
        from_row.addWidget(QLabel("From:"))
        self._charge_lo_label = QLabel(self._format_charge_pct(0.0))
        from_row.addWidget(self._charge_lo_label, 1)
        charge_layout.addLayout(from_row)

        self._charge_lo_slider = QSlider(Qt.Orientation.Horizontal)
        self._charge_lo_slider.setRange(CHARGE_SLIDER_MIN, CHARGE_SLIDER_MAX)
        self._charge_lo_slider.setValue(CHARGE_SLIDER_MIN)
        self._charge_lo_slider.valueChanged.connect(self._on_charge_lo_changed)
        self._charge_lo_slider.sliderReleased.connect(self._on_charge_released)
        charge_layout.addWidget(self._charge_lo_slider)

        to_row = QHBoxLayout()
        to_row.addWidget(QLabel("To:"))
        self._charge_hi_label = QLabel(self._format_charge_pct(1.0))
        to_row.addWidget(self._charge_hi_label, 1)
        charge_layout.addLayout(to_row)

        self._charge_hi_slider = QSlider(Qt.Orientation.Horizontal)
        self._charge_hi_slider.setRange(CHARGE_SLIDER_MIN, CHARGE_SLIDER_MAX)
        self._charge_hi_slider.setValue(CHARGE_SLIDER_MAX)
        self._charge_hi_slider.valueChanged.connect(self._on_charge_hi_changed)
        self._charge_hi_slider.sliderReleased.connect(self._on_charge_released)
        charge_layout.addWidget(self._charge_hi_slider)

        charge_reset_btn = QPushButton("Reset")
        charge_reset_btn.clicked.connect(self._reset_charge_percentile)
        charge_layout.addWidget(charge_reset_btn)

        tab4_layout.addWidget(charge_group)

        show_all_btn = QPushButton("Show All")
        show_all_btn.clicked.connect(self._on_show_all_clicked)
        tab4_layout.addWidget(show_all_btn)

        self._filter_scroll = QScrollArea()
        self._filter_scroll.setWidgetResizable(True)
        self._filter_content = QWidget()
        self._filter_layout = QVBoxLayout()
        self._filter_layout.addWidget(QLabel("Load a dataset to filter by labels."))
        self._filter_layout.addStretch()
        self._filter_content.setLayout(self._filter_layout)
        self._filter_scroll.setWidget(self._filter_content)
        tab4_layout.addWidget(self._filter_scroll)

        tabs.addTab(tab4, "Filter")

        return panel
