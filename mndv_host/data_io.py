"""Dataset generation, save/load, frames build/load"""

import html
import subprocess
import sys
import time

import pathlib as pl
from PyQt6.QtWidgets import (QApplication, QFileDialog, QDialog)
from PyQt6.QtCore import Qt

import mndv_data as nd_data


# Import centralized constants

from mndv_constants import PARALLAX_SLIDER
from mndv_host.dialogs import BatchChoiceDialog, DatasetDialog, ExamplesDialog
from mndv_host.common import (log, SCRIPT_DIR, DATASETS_DIR)


class DataMixin:
    """Dataset generation, save/load, frames build/load — mixed into mndv.MainWindow (shares its state via self)."""

    def _generate_test_data(self):
        """Generate test data: create dataset with dialog, then load it."""
        # Get parameters from UI
        num_heads = int(self.heads_input.text() or "1")

        if num_heads == 0:
            self._rebuild_clients(0)
            self.xyzsc_list = []
            self.loaded_data = None
            self.current_ds_dir = None
            self.current_frames_id = None
            self._set_dataset_info(None)
            self.array_slider.setRange(0, 0)
            self.array_slider.setValue(0)
            log.info(f" All clients destroyed, no data generated")
            return

        # Create dataset with dialog
        ds_dir = self._on_save_data()
        if not ds_dir:
            return  # User cancelled

        # Load the saved dataset
        self._load_dataset(ds_dir)

    def _generate_examples(self):
        """Generate Examples: chooser dialog, then build the selected example datasets.

        Always 1 head. Geometric shapes at 3D, 4D, 5D + the dialog's extra dimension (not the Data
        tab's Dims); each has 4 scaled layers, a ~10deg rotation field and a distance charge, with
        frames pre-built. Points and frames (Rots x Steps) come from the Data tab. Neural-network
        embeddings (opt-in) run generate_datasets.py --dims <extra> in the background.
        """
        import example_datasets

        n_points = int(self.points_input.text() or "1000")
        n_rot = int(self.n_rot_input.text() or "10")
        n_steps = int(self.n_steps_input.text() or "180")

        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        dlg = ExamplesDialog(n_points, n_rot, n_steps, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        extra_dim = dlg.extra_dim()
        if dlg.nn_selected():
            self._start_nn_examples(extra_dim)
        keys = dlg.selected_examples()
        if not keys:
            return
        log.info(f" Generating example datasets {keys}: 3/4/5D + {extra_dim}D, 1 head "
                 f"(frames {n_rot}x{n_steps}) — this may take a while...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            created = example_datasets.generate_example_datasets(
                DATASETS_DIR, extra_dim,
                n_rot=n_rot, n_steps=n_steps, n_points=n_points,
                force=False, log_fn=lambda m: log.info(m), examples=keys,
            )
        finally:
            QApplication.restoreOverrideCursor()
        log.info(f" Done — {len(created)} example datasets created")
        self.statusBar().showMessage(f"Generated {len(created)} example datasets in datasets/ — use Data → Load...", 10000)

    def _start_nn_examples(self, n_dims):
        """Run generate_datasets.py --dims n_dims (PCA / UMAP / FCN / CNN embeddings from
        datasets_config.yml) in the background."""
        proc = getattr(self, '_nn_examples_proc', None)
        if proc is not None and proc.poll() is None:
            log.info(" Neural-network examples are already being generated")
            return
        self._nn_examples_proc = subprocess.Popen(
            [sys.executable, str(SCRIPT_DIR / 'generate_datasets.py'), '--dims', str(n_dims)], cwd=str(SCRIPT_DIR))
        log.info(f" Started neural-network example generation ({n_dims}D) in the background "
                 "(generate_datasets.py); progress in this terminal and logs/generate_datasets_*.log")

    def _on_save_data(self):
        """Create new dataset with Nd point cloud data.

        Returns:
            Dataset directory path if saved, None if cancelled
        """
        # Get parameters from UI
        num_heads = int(self.heads_input.text() or "1")
        n = int(self.points_input.text() or "1000")
        d = int(self.dims_input.text() or "10")

        if num_heads == 0:
            log.info(" Cannot save data with 0 heads")
            return None

        # Ensure datasets root exists
        DATASETS_DIR.mkdir(parents=True, exist_ok=True)

        # Get dataset name via directory dialog
        ds_dir = QFileDialog.getExistingDirectory(
            self, "Select or Create Dataset Directory",
            str(DATASETS_DIR),
            QFileDialog.Option.ShowDirsOnly
        )
        if not ds_dir:
            return None  # User cancelled

        ds_dir = pl.Path(ds_dir)

        # Generate and save Nd data
        data = nd_data.generate_nd_data(num_heads, n, d, base_seed=42)
        nd_data.save_dataset_nd(ds_dir, data)

        log.info(f" Saved Nd data to {ds_dir}: {num_heads} heads, {n} samples, {d} dims")
        return ds_dir

    def _on_load_data(self):
        """Load dataset from directory dialog."""
        # Ensure datasets root exists
        DATASETS_DIR.mkdir(parents=True, exist_ok=True)

        # Select dataset directory
        ds_dir = QFileDialog.getExistingDirectory(
            self, "Select Dataset Directory",
            str(DATASETS_DIR),
            QFileDialog.Option.ShowDirsOnly
        )
        if ds_dir:
            self._load_dataset(pl.Path(ds_dir))

    def _load_dataset(self, ds_dir):
        """Load dataset from directory.

        Args:
            ds_dir: Path to dataset directory containing nd.pkl, OR a batch
                container holding `bNNN/` sub-datasets (a chooser is shown).
        """
        ds_dir = pl.Path(ds_dir)

        # Batch container detection — if no nd.pkl but bNNN/ children exist,
        # let the user pick which batch to open, then recurse with the child.
        if nd_data.is_batch_container(ds_dir):
            batches = nd_data.list_batches(ds_dir)
            log.info(f" Detected batch container {ds_dir.name} with {len(batches)} sub-datasets")
            dlg = BatchChoiceDialog(ds_dir, batches, self)
            if dlg.exec() != QDialog.DialogCode.Accepted or dlg.selected_path is None:
                return
            self._load_dataset(dlg.selected_path)
            return

        # Load and validate Nd data
        try:
            data = nd_data.load_dataset_nd(ds_dir)
        except FileNotFoundError:
            log.error(f" No nd.pkl found in {ds_dir}")
            return
        except ValueError as e:
            log.error(f" Error loading dataset: {e}")
            return

        num_heads = data['n_heads']
        n_samples = data['n_samples']
        n_dims = data['n_dims']

        log.info(f" Loading dataset {ds_dir.name}: {num_heads} heads, {n_samples} samples, {n_dims} dims")

        # Store dataset info
        self.loaded_data = data
        self.current_ds_dir = ds_dir
        self.frames_info = nd_data.load_frames_info(ds_dir)

        # Reset label filter and rebuild Filter tab
        self._label_filter = {}
        self._rebuild_filter_tab()
        # Reset charge percentile too — distributions differ per dataset
        if hasattr(self, '_charge_lo_slider'):
            self._charge_abs_checkbox.blockSignals(True)
            self._charge_abs_checkbox.setChecked(False)
            self._charge_abs_checkbox.blockSignals(False)
            self._charge_use_abs = False
            self._reset_charge_percentile()
        else:
            self._send_point_mask()  # Send null mask to clear any previous mask on clients

        # Load frames_info and show selection dialog (even if no frames yet)
        dialog = DatasetDialog(ds_dir, self.frames_info, n_heads=num_heads, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            log.info(" Frame configuration dialog cancelled - nothing loaded")
            return

        result = dialog.get_result()
        if result is None:
            return

        frames_id, n_rot, n_steps, generate_new, stereo = result
        self.current_frames_id = frames_id

        # Stereo: a 1-head dataset shown as 2 viewports (eyes -1/+1), both bound
        # to data-head 0. Otherwise one client per data head, no parallax.
        self.stereo_mode = bool(stereo) and num_heads == 1
        if self.stereo_mode:
            self.head_source = [0, 0]
            self.head_eye = [-1, +1]
        else:
            self.head_source = list(range(num_heads))
            self.head_eye = [0] * num_heads
        display_heads = len(self.head_source)
        # Parallax only applies to stereo views: default -0.017 there, 0 (and disabled) otherwise.
        self.parallax_widget.setValue(PARALLAX_SLIDER.slider_default if self.stereo_mode else 0)
        self.parallax_widget.setEnabled(self.stereo_mode)

        # Update UI with selected params
        self.n_rot_input.setText(str(n_rot))
        self.n_steps_input.setText(str(n_steps))

        # Broadcast samples info to display clients. Display owns the kind
        # decision: it loads the file and reads `sample_display_kind` from
        # the namespaced schema itself. Host just points at the file. We
        # prefer samples.npz when present and fall back to legacy samples.pkl.
        samples_npz = ds_dir / 'samples.npz'
        samples_pkl = ds_dir / 'samples.pkl'
        if samples_npz.exists() or samples_pkl.exists():
            labels = {}
            for k, v in data.get('labels', {}).items():
                if hasattr(v, 'tolist'):
                    labels[k] = v.tolist()
                else:
                    labels[k] = v

            samples_file = 'samples.npz' if samples_npz.exists() else 'samples.pkl'
            self._broadcast_to_displays({
                'type': 'LOAD_SAMPLES',
                'samples_file': samples_file,
                'data_dir': str(ds_dir),
                'labels': labels,
            })
            log.info(f" Broadcast samples file to displays (file={samples_file})")

        # Update UI inputs
        self.heads_input.setText(str(num_heads))
        self.points_input.setText(str(n_samples))
        self.dims_input.setText(str(n_dims))

        # Update color mode dropdown with available modes
        available_colors = nd_data.get_available_color_modes(data)
        current_color = self.color_mode_combo.currentText()
        self.color_mode_combo.blockSignals(True)
        self.color_mode_combo.clear()
        self.color_mode_combo.addItems(available_colors)
        if current_color in available_colors:
            self.color_mode_combo.setCurrentText(current_color)
        self.color_mode_combo.blockSignals(False)

        # Rebuild clients/viewports if count changed (stereo = 2 views for 1 head)
        self._rebuild_clients(display_heads)

        # Build frames if needed, or set up UI for existing frames
        if generate_new:
            self._build_frames()
        else:
            # Set up UI for existing frames
            num_frames = n_rot * n_steps
            self.xyzsc_list = list(range(num_frames))
            self.array_slider.setRange(0, num_frames - 1)
            self.array_slider.setValue(0)

        self._set_dataset_info(ds_dir, num_heads, n_samples, n_dims, self.current_frames_id,
                               n_rot, n_steps, self.stereo_mode)

        # Wait for clients to connect (renderers = display heads, stereo => 2)
        expected_clients = display_heads + len(self.display_processes)
        if self.zmq_thread._client_count < expected_clients:
            log.info(f" Waiting for {expected_clients} clients to connect ({display_heads} renderers + {len(self.display_processes)} displays)...")
            for i in range(6000):  # Wait up to 10 minutes
                QApplication.processEvents()
                time.sleep(0.1)
                if self.zmq_thread._client_count >= expected_clients:
                    break
                if self.zmq_thread.cleaning_up:
                    break
                if i % 100 == 99:
                    log.info(f" Still waiting... {self.zmq_thread._client_count}/{expected_clients} clients connected")
            log.info(f" {self.zmq_thread._client_count} clients connected")

        # Load frames into renderers
        self._load_norm_frames()

    def _set_dataset_info(self, ds_dir, n_heads=0, n_points=0, n_dims=0, frames_id=None,
                          n_rot=0, n_steps=0, stereo=False):
        """Show which dataset is loaded, with its params, on the Data tab (None = nothing loaded)."""
        if ds_dir is None:
            self.dataset_info_label.setText("No dataset loaded")
            return
        ds_dir = pl.Path(ds_dir)
        try:
            name = ds_dir.resolve().relative_to(DATASETS_DIR.resolve()).as_posix()
        except ValueError:
            name = ds_dir.as_posix()
        views = " (stereo, 2 views)" if stereo else ""
        frames = (f"frames_{frames_id:05d}: {n_rot} rot × {n_steps} steps = {n_rot * n_steps} frames"
                  if frames_id is not None else "no frames")
        self.dataset_info_label.setText(
            f"<b>{html.escape(name)}</b><br>{n_heads} head{'' if n_heads == 1 else 's'}{views} · {n_points:,} points · {n_dims} dims<br>{frames}")
        self.dataset_info_label.setToolTip(str(ds_dir))

    def _build_frames(self):
        """Build frame projections for current dataset and frames_id.

        Generates one projection file per (head, norm_mode) combination
        in the frames_{frames_id}/ subdirectory.
        """
        if self.loaded_data is None or self.current_ds_dir is None:
            log.info(" No dataset loaded, cannot build frames")
            return

        n_rot = int(self.n_rot_input.text() or "10")
        n_steps = int(self.n_steps_input.text() or "180")

        if self.current_frames_id is None:
            self.current_frames_id = nd_data.get_next_frames_id(self.frames_info)

        nd_data.build_frames(
            self.current_ds_dir, self.loaded_data,
            n_rot, n_steps, self.current_frames_id,
            log_fn=log.info,
        )

        # Sync in-memory frames_info from disk (build_frames updated it)
        self.frames_info = nd_data.load_frames_info(self.current_ds_dir)

        # Update UI
        num_frames = n_rot * n_steps
        self.xyzsc_list = list(range(num_frames))
        self.array_slider.setRange(0, num_frames - 1)
        self.array_slider.setValue(0)

    def _load_norm_frames(self):
        """Tell clients to load frames for the currently selected norm mode."""
        if self.loaded_data is None or self.current_ds_dir is None:
            return

        if self.current_frames_id is None:
            log.warning(" No frames_id set, cannot load frames")
            return

        norm_mode = self.norm_mode_combo.currentText()
        frames_id = self.current_frames_id

        log.info(f" Loading frames #{frames_id} norm={norm_mode} for {self.num_clients} views")

        # Get relative path from script directory to frame files. Each display
        # client loads its data-head's frames (stereo: both clients -> head 0).
        script_dir = pl.Path(__file__).parent.parent  # repo root (this file is mndv_host/data_io.py)
        for client_idx in range(self.num_clients):
            frame_path = nd_data.get_frame_filepath(
                self.current_ds_dir, frames_id, self._data_head(client_idx), norm_mode
            )
            # Convert to path relative to script directory
            try:
                relative_path = frame_path.relative_to(script_dir)
            except ValueError:
                # Path is not under script_dir, use absolute
                relative_path = frame_path

            self.zmq_thread.send_command(client_idx, {
                'cmd': 'LOAD_FRAMES_FILE',
                'path': str(relative_path)
            })

        # Render is triggered in _on_response_received once each client
        # confirms frame_count — that path also syncs all UI settings first.

    def _on_color_mode_changed(self):
        """Handle color mode change - rebuild all projections."""
        color_mode = self.color_mode_combo.currentText()
        self._broadcast_to_renderers({'cmd': 'SET_COLOR_MODE', 'color_mode': color_mode})
        self._render_all()

    def _on_point_modifier_changed(self):
        """Handle point modifier mode change."""
        mode = self.point_modifier_combo.currentText()
        self._broadcast_to_renderers({'cmd': 'SET_POINT_MODIFIER', 'mode': mode})
        self._render_all()

    def _on_field_modifier_changed(self):
        """Handle field modifier mode change."""
        mode = self.field_modifier_combo.currentText()
        self._broadcast_to_renderers({'cmd': 'SET_FIELD_MODIFIER', 'mode': mode})
        self._render_all()

    def _on_norm_mode_changed(self):
        """Handle normalization mode change - just load different files."""
        if self.loaded_data is not None:
            self._load_norm_frames()

    def _render_all(self):
        """Request render from all clients."""
        for vp in self.viewports:
            vp.request_render()
