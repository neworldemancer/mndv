"""Dataset / batch selection dialogs."""


from PyQt6.QtWidgets import (QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton,
                             QGroupBox, QCheckBox, QDialog, QDialogButtonBox, QLineEdit,
                             QListWidget, QListWidgetItem, QSpinBox, QFormLayout, QFrame)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIntValidator

import yaml

import mndv_data as nd_data
from mndv_host.common import SCRIPT_DIR, DATASETS_DIR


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


def _fmt_seconds(s):
    """Rough duration for the UI: '~8 s', '~2 min'."""
    return f"~{max(1, round(s))} s" if s < 90 else f"~{round(s / 60)} min"


def nn_example_names(n_dims):
    """Datasets generate_datasets.py --dims n_dims creates from datasets_config.yml:
    {dataset}z_{model type key}{n_dims}, e.g. mnistz_fcn10 (see override_model_dims)."""
    import re
    try:
        with open(SCRIPT_DIR / 'datasets_config.yml', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
    except OSError:
        return []
    on = lambda d: [k for k, v in (d or {}).items() if (v or {}).get('enabled', True)]
    return [f"{ds}z_{re.sub(r'[0-9]+$', '', m)}{n_dims}" for ds in on(cfg.get('datasets')) for m in on(cfg.get('models'))]


class ExamplesDialog(QDialog):
    """Modal chooser for Generate Examples. Examples are always 1 head; geometric shapes are built
    at 3D, 4D, 5D plus one extra dimension set here (independent of the Data tab's Dims), which
    also sets the MNIST-UMAP and neural-network embedding dimension. One checkbox per family, with
    the datasets it creates, already-generated ones struck through, and a rough time estimate.
    Synthetic shapes are on by default; MNIST and the neural-network embeddings are opt-in."""

    NN_KEY = 'nn'
    DEFAULT_EXTRA_DIM = 10

    def __init__(self, n_points, n_rot, n_steps, parent=None):
        super().__init__(parent)
        import example_datasets
        self._ex = example_datasets
        self._n_points, self._n_rot, self._n_steps = n_points, n_rot, n_steps
        self.setWindowTitle("Generate Examples")
        self.setMinimumWidth(540)
        self._rows = {}           # key -> dict(cb, info, est, label, fixed)
        layout = QVBoxLayout(self)

        hdr = QLabel("Examples are single-head (use <i>Load as stereo</i> for a stereo pair). Geometric shapes "
                     "are built at <b>3D, 4D, 5D</b> and the extra dimension below; it also sets the MNIST-UMAP "
                     f"and neural-network embedding dimension. Points {n_points} and frames {n_rot} × {n_steps} "
                     "come from the Data tab. Existing datasets are skipped. Times are rough (fast desktop).")
        hdr.setWordWrap(True)
        layout.addWidget(hdr)

        dim_row = QHBoxLayout()
        dim_row.addWidget(QLabel("Extra dimension:"))
        self.dim_input = QLineEdit(str(self.DEFAULT_EXTRA_DIM))
        self.dim_input.setValidator(QIntValidator(3, 64))
        self.dim_input.setFixedWidth(50)
        self.dim_input.textChanged.connect(self._refresh)
        dim_row.addWidget(self.dim_input)
        dim_row.addStretch()
        layout.addLayout(dim_row)

        groups = [("Synthetic shapes", [k for k, v in example_datasets.EXAMPLES.items() if v['default']]),
                  ("Real data (optional)", [k for k, v in example_datasets.EXAMPLES.items() if not v['default']])]
        for title, keys in groups:
            box = QGroupBox(title)
            bl = QVBoxLayout(box)
            for key in keys:
                meta = example_datasets.EXAMPLES[key]
                self._add_row(bl, key, meta['label'], meta['default'])
            layout.addWidget(box)

        nn_box = QGroupBox("Neural-network embeddings (optional)")
        self._add_row(QVBoxLayout(nn_box), self.NN_KEY, "MNIST + Fashion-MNIST × PCA / UMAP / FCN / CNN", False)
        layout.addWidget(nn_box)

        self._total = QLabel()
        layout.addWidget(self._total)
        buttons = QDialogButtonBox()
        buttons.addButton("Generate", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._refresh()

    def _add_row(self, layout, key, label, default):
        cb = QCheckBox()
        cb.setChecked(default)
        cb.toggled.connect(self._update_total)
        info = QLabel()
        info.setWordWrap(True)
        info.setContentsMargins(22, 0, 0, 4)
        layout.addWidget(cb)
        layout.addWidget(info)
        self._rows[key] = {'cb': cb, 'info': info, 'label': label, 'est': 0.0}

    def extra_dim(self):
        try:
            return min(64, max(3, int(self.dim_input.text())))
        except ValueError:
            return self.DEFAULT_EXTRA_DIM

    def _set_row(self, key, dims_text, names, existing, est_s, note):
        row = self._rows[key]
        missing = [n for n in names if n not in existing]
        suffix = ("  (already generated)" if names and not missing else
                  f"  {_fmt_seconds(est_s)}" if est_s is not None else "  (takes a while)")
        row['cb'].setText(f"{row['label']} — {dims_text}{suffix}")
        row['cb'].setEnabled(bool(missing))
        if not missing:
            row['cb'].setChecked(False)
        row['est'] = est_s or 0.0
        detail = ", ".join(f"<s>{n}</s>" if n in existing else n for n in names)
        row['info'].setText(f"<span style='color:gray'>{detail}{'<br>' if detail and note else ''}{note}</span>")

    def _refresh(self):
        d = self.extra_dim()
        for p in self._ex.example_plan(DATASETS_DIR, d, self._n_points, self._n_rot, self._n_steps):
            self._set_row(p['key'], ", ".join(f"{x}D" for x in p['dims']), p['datasets'], p['existing'],
                          p['est_s'], p['note'])
        nn_names = nn_example_names(d)
        self._set_row(self.NN_KEY, f"{d}D", nn_names, [n for n in nn_names if (DATASETS_DIR / n).exists()], None,
                      "Runs generate_datasets.py in the background (progress in the terminal and "
                      "logs/generate_datasets_*.log). First use creates separate envs: PyTorch (envs/torch, "
                      "~4 GB download) and UMAP (envs/umap, ~350 MB). <b>Takes a while</b>: ~15 min with a fast "
                      "NVIDIA GPU once the envs exist (each network trains ~2 min), much longer on CPU.")
        self._update_total()

    def _update_total(self):
        t = sum(r['est'] for k, r in self._rows.items() if k != self.NN_KEY and r['cb'].isChecked())
        nn = self._rows[self.NN_KEY]['cb'].isChecked()
        self._total.setText(f"<b>Estimated: {_fmt_seconds(t)}</b>"
                            + (" + neural-network embeddings in the background (a while)" if nn else ""))

    def selected_examples(self):
        """Catalog keys for example_datasets.generate_example_datasets (NN excluded)."""
        return [k for k, r in self._rows.items() if k != self.NN_KEY and r['cb'].isChecked()]

    def nn_selected(self):
        return self._rows[self.NN_KEY]['cb'].isChecked()
