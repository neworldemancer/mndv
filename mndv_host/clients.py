"""Render-head and display-client lifecycle, ZMQ callbacks, settings sync"""

import sys
import time
import subprocess
import math

import pathlib as pl


from mndv_utils import AutoFPSController

# Import centralized constants

from mndv_host.viewport import ViewportWidget
from mndv_host.common import (log, SCRIPT_DIR, _child_output, _read_child_output)


class ClientsMixin:
    """Render-head and display-client lifecycle, ZMQ callbacks, settings sync — mixed into mndv.MainWindow (shares its state via self)."""

    def _spawn_display_clients(self):
        """Spawn display client processes based on config.

        Resolution: try `{name}_display_client.py` first (legacy single-purpose
        clients like `image`), then `{name}.py` (e.g. the unified
        `display_client`).
        """
        clients = self.config.get('displays', {}).get('clients', [])
        script_dir = pl.Path(__file__).parent.parent  # repo root (this file is mndv_host/clients.py)

        for client_name in clients:
            candidates = [
                script_dir / f"{client_name}_display_client.py",
                script_dir / f"{client_name}.py",
            ]
            script_path = next((p for p in candidates if p.exists()), None)
            if script_path is None:
                log.warning(f" Display client not found for {client_name!r} "
                            f"(tried: {[p.name for p in candidates]})")
                continue
            log.info(f" Spawning display client: {client_name} -> {script_path.name}")
            try:
                out = _child_output(f"display_{client_name}")
                proc = subprocess.Popen(
                    [sys.executable, str(script_path), '--port', str(self.port), '--name', client_name],
                    cwd=str(script_dir), stdout=out, stderr=subprocess.STDOUT,
                )
                out.close()
                proc.out_path = out.name
                self.display_processes.append((client_name, proc))
            except Exception as e:
                log.warning(f" Failed to spawn {client_name}: {e}")

    def _kill_display_clients(self):
        """Terminate all display client processes."""
        if not self.display_processes:
            return

        # Send quit message to all display clients via ZMQ
        self._broadcast_to_displays({'type': 'QUIT'})
        time.sleep(0.5)  # Give time to process quit

        # Terminate processes
        for name, proc in self.display_processes:
            try:
                proc.terminate()
                proc.wait(timeout=2)
                log.info(f" Display '{name}' terminated")
            except:
                try:
                    proc.kill()
                    log.info(f" Display '{name}' killed")
                except:
                    pass
        self.display_processes.clear()

    def _broadcast_to_renderers(self, cmd: dict):
        """Send command to all registered head renderer clients."""
        self.zmq_thread.send_to_all(cmd, type_filter='head_renderer')

    def _broadcast_to_displays(self, msg: dict):
        """Send message to all registered display clients."""
        self.zmq_thread.send_to_all(msg, type_filter='display')

    def _rebuild_clients(self, num_heads):
        """Rebuild clients and viewports for new head count."""
        if num_heads == self.num_clients:
            return  # No change needed

        log.info(f" Rebuilding: {self.num_clients} -> {num_heads} heads")

        # Kill excess clients if shrinking
        while len(self.wsl_processes) > num_heads:
            proc = self.wsl_processes.pop()
            killed_id = len(self.wsl_processes)
            log.info(f" Killing excess client {killed_id}")
            # Send QUIT command before terminating
            self.zmq_thread.send_command(killed_id, {'cmd': 'QUIT'})
            # Removed from ZMQ tracking when quit akn received

            time.sleep(0.6)  # Give time to process quit
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception as e:
                log.info(f" Error terminating client: {e}")

        # Drop maximize state — viewports being recreated
        self._maximized_head = None
        self._maximized_orig_pos = None
        self._grid_dims = (0, 0)

        # Clear viewport grid
        for vp in self.viewports:
            self.grid_layout.removeWidget(vp)
            vp.deleteLater()
        self.viewports.clear()

        # Clear grid stretches
        for i in range(self.grid_layout.rowCount()):
            self.grid_layout.setRowStretch(i, 0)
        for i in range(self.grid_layout.columnCount()):
            self.grid_layout.setColumnStretch(i, 0)

        # Calculate new grid dimensions (handle 0 heads case)
        if num_heads == 0:
            grid_cols = 0
            grid_rows = 0
            log.info(f" All clients destroyed")
        else:
            grid_cols = math.ceil(math.sqrt(num_heads))
            grid_rows = math.ceil(num_heads / grid_cols)
            log.info(f" Creating {grid_rows}x{grid_cols} viewport grid for {num_heads} heads")

        # Create new viewports
        for i in range(num_heads):
            vp = ViewportWidget(i, config=self.config)
            vp.send_command = self._send_command
            vp.on_scale_changed = self._on_viewport_scale_changed
            vp.hover_entered.connect(self._on_viewport_hover_entered)
            vp.hover_left.connect(self._on_viewport_hover_left)
            vp.double_clicked.connect(self._on_viewport_double_clicked)
            self.viewports.append(vp)
            row, col = i // grid_cols, i % grid_cols
            self.grid_layout.addWidget(vp, row, col)

        # Remember grid dimensions for maximize span
        self._grid_dims = (grid_rows, grid_cols)

        # Set equal stretch for all rows and columns
        for r in range(grid_rows):
            self.grid_layout.setRowStretch(r, 1)
        for c in range(grid_cols):
            self.grid_layout.setColumnStretch(c, 1)

        # Spawn additional clients if growing
        old_count = len(self.wsl_processes)
        self.num_clients = num_heads

        # wait to let viewports initialize
        time.sleep(0.3)

        # get render dimensions
        if num_heads > 0:
            # take first vp
            vp = self.viewports[0]
            self.initial_width = vp.render_width
            self.initial_height = vp.render_height

        for i in range(old_count, num_heads):
            if sys.platform == 'win32':
                # Open3D offscreen rendering needs Linux: run the head in WSL
                cmd = [
                    "wsl", "bash", f"{self.wsl_script_dir}/mndv_cli_starter.sh",
                    str(i), str(self.initial_width), str(self.initial_height),
                    self.wsl_host_ip or "localhost", str(self.port),
                ]
                popen_kw = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            else:
                # macOS / Linux: run the head natively in the host's Python env
                cmd = [
                    sys.executable, str(SCRIPT_DIR / "mndv_cli.py"),
                    "--id", str(i), "--width", str(self.initial_width),
                    "--height", str(self.initial_height),
                    "--host", "127.0.0.1", "--port", str(self.port),
                ]
                popen_kw = dict(cwd=str(SCRIPT_DIR), start_new_session=True)
            log.info(f" Starting client {i}: {' '.join(cmd)}")

            out = _child_output(f"client_{i}")  # stdout+stderr -> logs/client_{i}.out
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, **popen_kw)
            out.close()
            proc.out_path = out.name
            self.wsl_processes.append(proc)
            time.sleep(0.5)  # Stagger startups
            if proc.poll() is not None:
                log.error(f" Client {i} failed to start (exit {proc.returncode}). Output:\n{_read_child_output(proc)}")

        log.info(f" Now have {len(self.wsl_processes)} clients, {len(self.viewports)} viewports")
        
        # Initialize or update AutoFPSController
        if num_heads > 0:
            if self._auto_fps_controller is None:
                self._auto_fps_controller = AutoFPSController(
                    client_count=num_heads,
                    on_all_received=self._advance_frame,
                    on_display_images=self._display_auto_fps_images
                )
            else:
                self._auto_fps_controller.set_client_count(num_heads)
        else:
            if self._auto_fps_controller:
                self._auto_fps_controller.enabled = False

    def _send_command(self, client_id, cmd):
        """Send command to specific client."""
        self.zmq_thread.send_command(client_id, cmd)

    def _on_port_bound(self, port: int):
        """Update port when ZMQ binds and spawn display clients."""
        if port != self.port:
            log.info(f" Port {self.port} in use, bound to {port}")
            self.port = port
        self._spawn_display_clients()

    def _on_client_registered(self, client_id, width, height):
        """Handle client registration."""
        log.info(f" Client {client_id} ready ({width}x{height})")
        self.status_label.setText(f"Clients: {self.zmq_thread._client_count}/{self.num_clients + len(self.display_processes)}")

    def _on_image_received(self, client_id, img_bytes, shape, render_ms):
        """Handle received image."""
        if not isinstance(client_id, int):  # display clients don't send images
            return
        # Try auto-FPS controller first
        if self._auto_fps_controller and self._auto_fps_controller.enabled:
            self._auto_fps_controller.on_image_received(
                client_id, (img_bytes, shape, render_ms)
            )
        elif 0 <= client_id < len(self.viewports):
            # Normal mode: update immediately
            self.viewports[client_id].set_image(img_bytes, shape, render_ms)
            self.timing_label.setText(f"Client {client_id}: {render_ms:.1f}ms")
    
    def _display_auto_fps_images(self, images: dict):
        """Display buffered auto-fps images (callback for AutoFPSController)."""
        max_ms = 0.0
        for cid, (img, shp, ms) in images.items():
            if 0 <= cid < len(self.viewports):
                self.viewports[cid].set_image(img, shp, ms)
            max_ms = max(max_ms, ms)
        self.timing_label.setText(f"All: {max_ms:.1f}ms")

    def _on_response_received(self, client_id, response):
        """Handle response from client."""
        if 'quit' in response:
            log.info(f" Client {client_id} acknowledged QUIT")
            self.zmq_thread.remove_client(client_id)
            self.status_label.setText(f"Clients: {self.zmq_thread._client_count}/{self.num_clients + len(self.display_processes)}")
            return
        elif 'error' in response:
            log.info(f" Client {client_id} error: {response['error']}")
            return

        if not isinstance(client_id, int):  # display client acks, nothing to do
            return
        # Print notable responses
        if 'frame_count' in response:  # response to LOAD_FRAMES_FILE
            log.info(f" Client {client_id}: loaded {response['frame_count']} frames")
            # Setup and render after successful frame load
            if 0 <= client_id < len(self.viewports):
                vp = self.viewports[client_id]
                # Send resize to match viewport
                self.zmq_thread.send_command(client_id, {
                    'cmd': 'RESIZE',
                    'width': vp.render_width,
                    'height': vp.render_height
                })
                # Apply all current settings from GUI to this client
                self._sync_all_settings_to_client(client_id)
                vp.request_render()
        elif 'point_index' in response:
            idx = response['point_index']
            x, y = response.get('query_x', 0), response.get('query_y', 0)
            if idx >= 0:
                # Build label info string
                label_info = ""
                labels = {}
                if hasattr(self, 'loaded_data') and self.loaded_data:
                    labels = self.loaded_data.get('labels', {})
                    if labels:
                        label_parts = []
                        for label_name, label_vals in labels.items():
                            if idx < len(label_vals):
                                label_parts.append(f"{label_name}={label_vals[idx]}")
                        if label_parts:
                            label_info = " [" + ", ".join(label_parts) + "]"

                log.info(f" Client {client_id}: Point at ({x},{y}) = index {idx}{label_info}")
                self.point_label.setText(f"Point: {idx}{label_info} (client {client_id})")

                # Broadcast to display clients
                self._broadcast_to_displays({
                    'type': 'POINT_QUERY',
                    'point_id': idx,
                    'head': client_id,
                    'client_id': client_id,
                    'x': x,
                    'y': y
                })
            else:
                log.info(f" Client {client_id}: No point at ({x},{y})")
                self.point_label.setText(f"Point: -- (client {client_id})")

    def _sync_all_settings_to_client(self, client_id):
        """Send all current UI settings to a specific client."""
        # Point size (using SliderWidget's get_send_value)
        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_POINT_SIZE', 
            'size': self.point_size_widget.get_send_value()
        })

        # Background color
        r = self.red_slider.value() / 100.0
        g = self.green_slider.value() / 100.0
        b = self.blue_slider.value() / 100.0
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_BACKGROUND', 'r': r, 'g': g, 'b': b})

        # Projection mode
        is_perspective = self.perspective_checkbox.isChecked()
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_PROJECTION', 'perspective': is_perspective})

        # Vector field settings
        show_field = self.show_field_checkbox.isChecked()
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_SHOW_FIELD', 'show': show_field})

        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_FIELD_SCALE', 
            'size': self.field_scale_widget.get_send_value()
        })

        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_FIELD_COLOR', 
            'gray': self.field_color_widget.get_send_value()
        })

        # Line width (with perspective factor)
        line_width_factor = 1. if is_perspective else 10.
        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_FIELD_LINE_WIDTH', 
            'width': self.field_line_width_widget.get_send_value() * line_width_factor
        })

        # Rendering settings
        self.zmq_thread.send_command(client_id, self._build_rendering_cmd())

        # Point mask (per data-head; stereo views both use head 0)
        self.zmq_thread.send_command(
            client_id, self._build_point_mask_cmd(self._data_head(client_id)))

        # Point modifier mode
        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_POINT_MODIFIER',
            'mode': self.point_modifier_combo.currentText()
        })

        # Field modifier mode
        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_FIELD_MODIFIER',
            'mode': self.field_modifier_combo.currentText()
        })

        # Stereo parallax: this client's eye, and the shared scale.
        eye = self.head_eye[client_id] if client_id < len(self.head_eye) else 0
        self.zmq_thread.send_command(client_id, {'cmd': 'SET_PARALLAX_EYE', 'eye': eye})
        self.zmq_thread.send_command(client_id, {
            'cmd': 'SET_PARALLAX',
            'scale': self.parallax_widget.get_send_value()
        })

    def _build_rendering_cmd(self):
        """Build SET_RENDERING command from current UI state."""
        msaa_text = self.msaa_combo.currentText()
        msaa = int(msaa_text.split()[0])
        return {
            'cmd': 'SET_RENDERING',
            'msaa': msaa,
            'antialiasing': self.aa_checkbox.isChecked(),
            'aa_temporal': self.aa_temporal_checkbox.isChecked(),
            'ambient_occlusion': self.ao_checkbox.isChecked(),
            'ao_ssct': self.ao_ssct_checkbox.isChecked(),
            'post_processing': self.postproc_checkbox.isChecked(),
            'shadowing': self.shadow_checkbox.isChecked(),
            'shadow_type': self.shadow_type_combo.currentText()
        }

    # =========================================================================
    # Label Filter (tab 4)
    # =========================================================================
