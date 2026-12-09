"""Control handlers: sliders, checkboxes, viewport maximize, animation"""


import numpy as np
from PyQt6.QtCore import Qt



# Import centralized constants



class ControlsMixin:
    """Control handlers: sliders, checkboxes, viewport maximize, animation — mixed into mndv.MainWindow (shares its state via self)."""

    def _unpack_colors(self, c):
        """Unpack color column."""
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
        return np.array(list(c), dtype=np.float32)

    def _request_frame_idx(self, idx):
        """Request frame index change (throttled)."""
        self._frame_idx_sender.request(idx)

    def _do_send_frame_idx_value(self, idx):
        """Callback for ThrottledSender - actually send frame index."""
        self._broadcast_to_renderers({'cmd': 'SET_FRAME_INDEX', 'index': idx})

    def _on_array_changed(self, value):
        """Handle array change - send just index to all clients."""
        if not self.xyzsc_list:
            return

        self.current_idx = value

        # Throttled frame index send
        self._request_frame_idx(value)

        self.array_label.setText(f"Array: {value}/{len(self.xyzsc_list)-1}")

        # Request renders
        self._render_all()

    def _on_point_size_changed(self, send_value):
        """Handle point size change. Receives send_value from SliderWidget."""
        self._broadcast_to_renderers({'cmd': 'SET_POINT_SIZE', 'size': send_value})
        self._render_all()

    def _on_background_changed(self):
        """Handle background change."""
        r = self.red_slider.value() / 100.0
        g = self.green_slider.value() / 100.0
        b = self.blue_slider.value() / 100.0
        self._broadcast_to_renderers({'cmd': 'SET_BACKGROUND', 'r': r, 'g': g, 'b': b})
        self._render_all()

    def _on_perspective_changed(self, state):
        """Handle perspective toggle."""
        is_perspective = (state == Qt.CheckState.Checked.value)
        self._broadcast_to_renderers({'cmd': 'SET_PROJECTION', 'perspective': is_perspective})
        self._render_all()

    def _on_viewport_scale_changed(self, source_id, distance):
        """Synchronize zoom across all viewports when sync scale is enabled."""
        if not self.sync_scale_checkbox.isChecked():
            return
        for vp in self.viewports:
            if vp.client_id != source_id:
                vp.camera_distance = distance
                vp._camera_dirty = True
                vp.request_render()

    def _on_viewport_hover_entered(self, client_id):
        """Show hovered head identity in the status bar."""
        n = len(self.viewports)
        self.statusBar().showMessage(f"Head {client_id} / {n - 1}  (head_renderer-{client_id:04d})")

    def _on_viewport_hover_left(self, client_id):
        """Restore default status bar message when hover leaves a viewport."""
        self.statusBar().showMessage(self._status_default)

    def _on_viewport_double_clicked(self, client_id):
        """Toggle maximize/restore for the head whose viewport was double-clicked."""
        if self._maximized_head == client_id:
            self._restore_maximized_viewport()
        else:
            if self._maximized_head is not None:
                # Different head was maximized — collapse first, then maximize the new one
                self._restore_maximized_viewport()
            self._maximize_viewport(client_id)

    def _maximize_viewport(self, client_id):
        if not (0 <= client_id < len(self.viewports)):
            return
        rows, cols = self._grid_dims
        if rows <= 0 or cols <= 0 or (rows == 1 and cols == 1):
            return  # nothing to maximize against
        vp = self.viewports[client_id]
        idx = self.grid_layout.indexOf(vp)
        if idx < 0:
            return
        row, col, rspan, cspan = self.grid_layout.getItemPosition(idx)
        self._maximized_orig_pos = (row, col, rspan, cspan)
        self._maximized_head = client_id

        # Hide siblings; re-add this widget spanning the full grid; raise z-order
        for other in self.viewports:
            if other is not vp:
                other.hide()
        self.grid_layout.removeWidget(vp)
        self.grid_layout.addWidget(vp, 0, 0, rows, cols)
        vp.raise_()
        vp.show()
        self.statusBar().showMessage(f"Head {client_id} maximized — double-click to restore")

    def _restore_maximized_viewport(self):
        if self._maximized_head is None or self._maximized_orig_pos is None:
            return
        client_id = self._maximized_head
        if 0 <= client_id < len(self.viewports):
            vp = self.viewports[client_id]
            row, col, rspan, cspan = self._maximized_orig_pos
            self.grid_layout.removeWidget(vp)
            self.grid_layout.addWidget(vp, row, col, rspan, cspan)
        for other in self.viewports:
            other.show()
        self._maximized_head = None
        self._maximized_orig_pos = None
        self.statusBar().showMessage(self._status_default)

    def _on_show_field_changed(self, state):
        """Handle show field checkbox."""
        show = (state == Qt.CheckState.Checked.value)
        self._broadcast_to_renderers({'cmd': 'SET_SHOW_FIELD', 'show': show})
        self._render_all()

    def _on_field_scale_changed(self, send_value):
        """Handle field size slider change. Receives send_value from SliderWidget."""
        self._broadcast_to_renderers({'cmd': 'SET_FIELD_SCALE', 'size': send_value})
        self._render_all()

    def _on_field_color_changed(self, send_value):
        """Handle field color slider change. Receives send_value from SliderWidget."""
        self._broadcast_to_renderers({'cmd': 'SET_FIELD_COLOR', 'gray': send_value})
        self._render_all()

    def _on_parallax_changed(self, send_value):
        """Handle stereo parallax slider change. Broadcast shared scale to renderers."""
        self._broadcast_to_renderers({'cmd': 'SET_PARALLAX', 'scale': send_value})
        self._render_all()

    def _on_field_line_width_changed(self, send_value):
        """Handle line width slider change. Receives send_value from SliderWidget."""
        # Apply perspective factor (lines appear thinner in orthographic mode)
        is_perspective = self.perspective_checkbox.isChecked()
        line_width_factor = 1. if is_perspective else 10.
        self._broadcast_to_renderers({'cmd': 'SET_FIELD_LINE_WIDTH', 'width': send_value * line_width_factor})
        self._render_all()

    def _on_rendering_changed(self, _=None):
        """Handle any rendering setting change."""
        # Enable/disable dependent checkboxes
        aa_enabled = self.aa_checkbox.isChecked()
        self.aa_temporal_checkbox.setEnabled(aa_enabled)
        if not aa_enabled:
            self.aa_temporal_checkbox.setChecked(False)

        ao_enabled = self.ao_checkbox.isChecked()
        self.ao_ssct_checkbox.setEnabled(ao_enabled)
        if not ao_enabled:
            self.ao_ssct_checkbox.setChecked(False)

        shadow_enabled = self.shadow_checkbox.isChecked()
        self.shadow_type_combo.setEnabled(shadow_enabled)

        # Send all rendering settings to clients
        self._broadcast_to_renderers(self._build_rendering_cmd())
        self._render_all()

    def _flush_auto_fps_images(self):
        """Display any buffered auto-fps images and clear state."""
        if self._auto_fps_controller:
            self._auto_fps_controller.flush()

    def _on_auto_play_changed(self, state):
        """Handle auto-play toggle."""
        if state == Qt.CheckState.Checked.value:
            if self.auto_fps_checkbox.isChecked():
                # Auto-FPS mode: enable controller and trigger first frame
                if self._auto_fps_controller:
                    self._auto_fps_controller.enabled = True
                self._advance_frame()
            else:
                # Fixed FPS mode: use timer
                fps = self.fps_slider.value()
                interval = int(1000 / fps)
                self.animation_timer.start(interval)
        else:
            self.animation_timer.stop()
            if self._auto_fps_controller:
                self._auto_fps_controller.enabled = False

    def _on_auto_fps_changed(self, state):
        """Handle auto-FPS toggle."""
        auto_fps = state == Qt.CheckState.Checked.value
        # Disable FPS slider when auto-fps is on
        self.fps_slider.setEnabled(not auto_fps)
        self.fps_label.setEnabled(not auto_fps)
        # Switch mode if auto-play is active
        if self.auto_play_checkbox.isChecked():
            if auto_fps:
                self.animation_timer.stop()
                if self._auto_fps_controller:
                    self._auto_fps_controller.enabled = True
                self._advance_frame()
            else:
                if self._auto_fps_controller:
                    self._auto_fps_controller.enabled = False
                fps = self.fps_slider.value()
                interval = int(1000 / fps)
                self.animation_timer.start(interval)

    def _on_fps_changed(self, value):
        """Handle FPS slider change."""
        self.fps_label.setText(f"{value} FPS")
        if self.auto_play_checkbox.isChecked() and not self.auto_fps_checkbox.isChecked():
            interval = int(1000 / value)
            self.animation_timer.setInterval(interval)

    def _advance_frame(self):
        """Advance to next frame (called by animation timer).

        Uses the same throttled render queue as mouse interactions to avoid jamming.
        """
        if not self.xyzsc_list:
            return

        next_idx = (self.current_idx + 1) % len(self.xyzsc_list)
        self.current_idx = next_idx

        # Update slider without triggering _on_array_changed callback
        self.array_slider.blockSignals(True)
        self.array_slider.setValue(next_idx)
        self.array_slider.blockSignals(False)

        self.array_label.setText(f"Array: {next_idx}/{len(self.xyzsc_list)-1}")

        # Throttled frame index send
        self._request_frame_idx(next_idx)

        # Use throttled rendering (same queue as mouse interactions)
        for vp in self.viewports:
            vp.request_render()

    def _reset_view(self):
        """Reset all viewports to default camera position."""
        default_distance = 6.0
        default_azimuth = 0.0
        default_elevation = 0.0
        default_center = [0.0, 0.0, 0.0]

        for vp in self.viewports:
            vp.camera_distance = default_distance
            vp.camera_azimuth = default_azimuth
            vp.camera_elevation = default_elevation
            vp.camera_center = default_center.copy()

        self._broadcast_to_renderers({
            'cmd': 'SET_CAMERA',
            'distance': default_distance,
            'azimuth': default_azimuth,
            'elevation': default_elevation,
            'center': default_center
        })
        self._render_all()
