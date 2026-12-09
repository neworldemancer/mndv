"""Dataset / batch selection dialogs."""


from PyQt6.QtWidgets import (QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton,
                             QGroupBox, QCheckBox, QDialog,
                             QListWidget, QListWidgetItem, QSpinBox, QFormLayout, QFrame)
from PyQt6.QtCore import Qt

import mndv_data as nd_data


# Import centralized constants



class BatchChoiceDialog(QDialog):
    """Modal dialog to pick one batch sub-dataset from a batch container.

    A "batch container" is `<name>/` with no `nd.pkl` but one or more
    `bNNN/` children that each contain `nd.pkl` (see
    `docs/data_format.md` § Batch container).
    """

    def __init__(self, container_dir, batch_paths, parent=None):
        super().__init__(parent)
        self.container_dir = container_dir
        self.batch_paths = batch_paths
        self.selected_path = None

        self.setWindowTitle(f"Select Batch — {container_dir.name}")
        self.setMinimumWidth(420)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            f"<b>{self.container_dir.name}</b> is a batch container with "
            f"{len(self.batch_paths)} sub-datasets.\nPick one to load:"
        ))

        self.batch_list = QListWidget()
        for p in self.batch_paths:
            item = QListWidgetItem(p.name)
            item.setData(Qt.ItemDataRole.UserRole, p)
            self.batch_list.addItem(item)
        if self.batch_paths:
            self.batch_list.setCurrentRow(0)
        self.batch_list.itemDoubleClicked.connect(lambda _i: self._on_load())
        layout.addWidget(self.batch_list)

        btn_row = QHBoxLayout()
        load_btn = QPushButton("Load")
        load_btn.clicked.connect(self._on_load)
        btn_row.addWidget(load_btn)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        layout.addLayout(btn_row)

    def _on_load(self):
        item = self.batch_list.currentItem()
        if item is None:
            return
        self.selected_path = item.data(Qt.ItemDataRole.UserRole)
        self.accept()


class DatasetDialog(QDialog):
    """Modal dialog for dataset frame selection/generation."""

    def __init__(self, ds_dir, frames_info, n_heads=1, parent=None):
        """Initialize dialog.

        Args:
            ds_dir: Path to dataset directory
            frames_info: Dict of frames_id -> {n_rot, n_steps, n_heads}
            n_heads: Number of heads in the dataset (stereo offered only for 1)
            parent: Parent widget
        """
        super().__init__(parent)
        self.ds_dir = ds_dir
        self.frames_info = frames_info
        self.n_heads = n_heads
        self.selected_frames_id = None
        self.selected_n_rot = None
        self.selected_n_steps = None
        self.generate_new = False
        self.stereo = False

        self.setWindowTitle("Select Frame Configuration")
        self.setMinimumWidth(400)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # Existing configurations list
        if self.frames_info:
            list_group = QGroupBox("Existing Configurations")
            list_layout = QVBoxLayout(list_group)

            self.config_list = QListWidget()
            for fid, info in sorted(self.frames_info.items()):
                n_rot = info['n_rot']
                n_steps = info['n_steps']
                n_heads = info.get('n_heads', '?')
                n_frames = n_rot * n_steps
                item = QListWidgetItem(
                    f"#{fid}: {n_rot} rotations x {n_steps} steps = {n_frames} frames (heads: {n_heads})"
                )
                item.setData(Qt.ItemDataRole.UserRole, fid)
                self.config_list.addItem(item)

            self.config_list.itemDoubleClicked.connect(self._on_item_double_clicked)
            list_layout.addWidget(self.config_list)

            load_btn = QPushButton("Load Selected")
            load_btn.clicked.connect(self._on_load_selected)
            list_layout.addWidget(load_btn)

            layout.addWidget(list_group)

        # Separator
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(separator)

        # Generate new configuration
        gen_group = QGroupBox("Generate New Configuration")
        gen_layout = QFormLayout(gen_group)

        self.n_rot_spin = QSpinBox()
        self.n_rot_spin.setRange(1, 100)
        self.n_rot_spin.setValue(10)
        gen_layout.addRow("Rotations:", self.n_rot_spin)

        self.n_steps_spin = QSpinBox()
        self.n_steps_spin.setRange(1, 360)
        self.n_steps_spin.setValue(180)
        gen_layout.addRow("Steps per rotation:", self.n_steps_spin)

        # Preview total frames
        self.frames_preview = QLabel("= 1800 frames")
        gen_layout.addRow("Total:", self.frames_preview)

        self.n_rot_spin.valueChanged.connect(self._update_frames_preview)
        self.n_steps_spin.valueChanged.connect(self._update_frames_preview)

        generate_btn = QPushButton("Generate")
        generate_btn.clicked.connect(self._on_generate)
        gen_layout.addRow(generate_btn)

        layout.addWidget(gen_group)

        # Stereo option — only meaningful for a single-head dataset.
        self.stereo_checkbox = QCheckBox("Load as stereo (1→2 heads, depth parallax)")
        self.stereo_checkbox.setEnabled(self.n_heads == 1)
        if self.n_heads != 1:
            self.stereo_checkbox.setToolTip("Stereo is available only for single-head datasets")
        layout.addWidget(self.stereo_checkbox)

        # Cancel button
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(cancel_btn)

    def _update_frames_preview(self):
        n_rot = self.n_rot_spin.value()
        n_steps = self.n_steps_spin.value()
        total = n_rot * n_steps
        self.frames_preview.setText(f"= {total} frames")

    def _on_item_double_clicked(self, item):
        self._on_load_selected()

    def _on_load_selected(self):
        if not hasattr(self, 'config_list') or not self.config_list.currentItem():
            return

        fid = self.config_list.currentItem().data(Qt.ItemDataRole.UserRole)
        info = self.frames_info[fid]

        self.selected_frames_id = fid
        self.selected_n_rot = info['n_rot']
        self.selected_n_steps = info['n_steps']
        self.generate_new = False
        self.stereo = self.stereo_checkbox.isChecked()
        self.accept()

    def _on_generate(self):
        self.selected_n_rot = self.n_rot_spin.value()
        self.selected_n_steps = self.n_steps_spin.value()

        # Check if this config already exists
        existing_id = nd_data.find_matching_frames_id(
            self.frames_info, self.selected_n_rot, self.selected_n_steps
        )
        if existing_id is not None:
            self.selected_frames_id = existing_id
            self.generate_new = False
        else:
            self.selected_frames_id = nd_data.get_next_frames_id(self.frames_info)
            self.generate_new = True

        self.stereo = self.stereo_checkbox.isChecked()
        self.accept()

    def get_result(self):
        """Get dialog result.

        Returns:
            Tuple of (frames_id, n_rot, n_steps, generate_new, stereo)
            or None if cancelled
        """
        if self.result() == QDialog.DialogCode.Accepted:
            return (self.selected_frames_id, self.selected_n_rot,
                    self.selected_n_steps, self.generate_new, self.stereo)
        return None
