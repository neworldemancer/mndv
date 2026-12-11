"""
NDV Display - ZeroMQ Client Renderer for Open3D OffscreenRenderer.

Connects to Qt host on port 5555 and waits for rendering commands.
Each instance has an ID used for routing.

One process per head (spawned by mndv.py; separate processes avoid the GIL and Open3D's
one-engine-per-process limit, and a renderer crash cannot take down the UI). Manual start:
    uv run python mndv_cli.py --id 0 [--host 127.0.0.1] [--port 5555] [--width W] [--height H]

"""

#import os
#os.environ['EGL_PLATFORM'] = 'surfaceless' 

import gc
import sys
import time
import argparse
import logging
import numpy as np
import open3d as o3d
import zmq
from zmq.utils.monitor import recv_monitor_message
import random
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, Callable

from mndv_cli_utils import FrameManager, DirtyFlagsManager, Frame, CommandDispatcher, hard_exit
from mndv_constants import APP_VERSION

# Config
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5555
WIDTH = 800
HEIGHT = 600

# Server crash detection
_HEARTBEAT_IVL_MS    = 5_000   # Send ZMTP heartbeat every 5s
_HEARTBEAT_TIMEOUT_MS = 15_000  # Hard-crash detection: disconnect if no heartbeat for 15s
_RECONNECT_GRACE_S   = 10.0    # After disconnect: exit if not reconnected within 10s


class Open3DRenderClient:
    """ZMQ client renderer - connects to Qt host via DEALER socket."""

    def __init__(self, client_id, host=DEFAULT_HOST, port=DEFAULT_PORT,
                 width=WIDTH, height=HEIGHT, logger=None):
        self.client_id = client_id
        self.port = port
        self.host = host
        self.width = width
        self.height = height
        self.log = logger or logging.getLogger(f"client_{client_id}")

        # Rendering state
        self.renderer = None
        # self.renderers_old = []       # Open3D <= 0.19 only: stashed renderers (see _initialize_renderer)
        self.scene = None
        self.material = None
        self.cloud = None               # o3d.t.geometry.PointCloud (float32 positions + colors) on the GPU
        self._cloud_field = None        # (N, 3) field vectors of the current cloud, or None
        self._pending_uploads = []      # clouds whose arrays Filament may still read (freed after next render)
        self._last_good_image = None    # last non-zero display frame (dropped-frame fallback)
        self._dropped_frames = 0        # all-zero renders recovered by a retry
        self._failed_frames = 0         # all-zero renders not recovered (fallback image / no pick)

        # Frame management
        self.frame_manager = FrameManager(logger=self.log)

        # Camera state
        self.camera_distance = 6.0
        self.camera_azimuth = 0.0
        self.camera_elevation = 0.0
        self.camera_center = np.array([0.0, 0.0, 0.0])

        # Settings
        self.background_color = [0.1, 0.1, 0.1, 1.0]
        self.point_size = 5.0
        self.is_perspective = True  # False for orthographic
        self.color_mode = 'point_id'
        self.point_modifier_mode = 'none'  # 'none' | 'sub_layer0' | 'swap' (xyz↔force)
        self._layer0_map: Optional[np.ndarray] = None  # per-point index of its layer-0 counterpart
        self.field_modifier_mode = 'force'  # 'force' (stored) | 'link_layers' | 'link_sequence' (computed)
        self._next_layer_map: Optional[np.ndarray] = None  # per-point index of its layer-(l+1) counterpart; last layer maps to self
        self._next_seq_map: Optional[np.ndarray] = None  # per-point index of its seq-(s+1) counterpart; last seq pos maps to self

        # Stereo parallax (1-head shown as 2 views). Each view shifts projected x
        # by depth: x' = x + eye * scale * (z - z0). eye=0 disables (normal view).
        self.parallax_eye = 0       # -1 left / +1 right / 0 off
        self.parallax_scale = 0.0   # slider value, [-0.1, +0.1]
        self.parallax_z0 = 0.0      # convergence depth (fixed for now)

        # Field visualization
        self.show_field = False
        self.field_scale = 0.1  # Length scale of field lines
        self.field_color = 0.8  # Grayscale 0.0-1.0
        self.field_line_width = 0.5  # Width of field lines
        self.field_line_set = None  # LineSet geometry for field

        # Point mask (set by SET_POINT_MASK, applied in set_points)
        self._point_mask: Optional[np.ndarray] = None

        # Rendering settings (View options)
        self.msaa_samples = 1
        self.antialiasing = False
        self.aa_temporal = False
        self.ambient_occlusion = False
        self.ao_ssct = False
        self.post_processing = True
        self.shadowing = False
        self.shadow_type = 'PCF'
        
        # Dirty flags manager - tracks what needs updating before render
        self._dirty = DirtyFlagsManager()
        self._dirty.register('frame')      # Frame data changed
        self._dirty.register('field', depends_on=['frame'])  # Field needs rebuild (depends on frame)
        self._dirty.register('camera', depends_on=['frame'])  # Camera needs update (depends on frame for centering)
        self._dirty.register('rendering')  # Rendering settings changed

        # ZMQ
        self.context = None
        self.socket = None

        # Queue monitoring
        self.total_received = 0
        self.total_sent = 0
        self._last_log_time = 0
        self._cmd_counts = {}  # command type -> count

        # Render timing and throttling
        self._cached_render = None  # Last rendered image (img_array, render_ms)
        self._render_times = []  # Last N render times in ms
        self._render_times_max = 10
        self._last_render_time = 0  # time.perf_counter() of last render
        self._render_total = 0

        # Note: Camera dirty flag is now managed by self._dirty

        # Queue monitoring
        self._recv_intervals_max = 20
        self._recv_intervals = []  # recent recv intervals in ms
        self._total_handled = 0  # total commands handled

        # Command dispatcher for handling ZMQ commands
        self._dispatcher = CommandDispatcher(logger=self.log)
        self._register_command_handlers()
        
        self._initialize_renderer()

    def _initialize_renderer(self):
        """
        Initialize Open3D OffscreenRenderer.

        The old renderer is freed, not kept: with Open3D 0.20 on Vulkan every live
        OffscreenRenderer holds 4 of Filament's 32 per-process GPU timer queries, so
        keeping old ones alive kills the head on the 9th renderer ("More than 32
        timers are not supported."). Deleting renderers crashed older Open3D
        builds; it is safe on 0.20 (probed: 30 create/delete cycles).
        For Open3D <= 0.19 (OpenGL, deleting crashes): swap in the commented stash lines.
        """

        try:
            if self.renderer is not None:
                self.scene = None
                self.cloud = None
                self.material = None
                self.field_line_set = None
                self.field_material = None
                # Open3D <= 0.19: stash the old renderer instead of freeing it (deleting crashed there)
                # self.renderers_old.append(self.renderer)
                # self.renderer = None
                self.renderer.scene.clear_geometry()
                self.renderer = None   # last reference: frees the Filament renderer
                gc.collect()

            self.renderer = o3d.visualization.rendering.OffscreenRenderer(self.width, self.height)

            self.scene = self.renderer.scene
            self.scene.set_background(self.background_color)

            self.material = o3d.visualization.rendering.MaterialRecord()
            self.material.shader = "defaultUnlit"
            self.material.point_size = self.point_size

            # Material for field LineSet
            self.field_material = o3d.visualization.rendering.MaterialRecord()
            self.field_material.shader = "unlitLine"
            self.field_material.line_width = self.field_line_width

            self.log.info(f"Renderer initialized {self.width}x{self.height}")
            return True

        except Exception as e:
            self.log.exception(f"Renderer init failed: {e}")
            return False

    def _flush_logs(self):
        """Flush all log handlers to ensure logs are written immediately."""
        for handler in self.log.handlers:
            handler.flush()

    def _update_camera(self):
        """Update camera from spherical coordinates."""
        if self.scene is None:
            return

        azimuth_rad = np.radians(self.camera_azimuth)
        elevation_rad = np.radians(self.camera_elevation)

        x = self.camera_distance * np.cos(elevation_rad) * np.sin(azimuth_rad)
        y = self.camera_distance * np.sin(elevation_rad)
        z = self.camera_distance * np.cos(elevation_rad) * np.cos(azimuth_rad)

        eye = self.camera_center + np.array([x, y, z])
        up = [0, 1, 0]

        self.scene.camera.look_at(self.camera_center.tolist(), eye.tolist(), up)

        # Set projection mode
        aspect = self.width / self.height if self.height > 0 else 1.0
        near = -1_000_000.0  # ortho: keep points behind the eye visible
        far = 1_000_000.0
        if self.is_perspective:
            fov = 60.0  # Field of view in degrees
            # perspective needs 0 < near < far (Open3D 0.20 raises otherwise) and a bounded far/near ratio
            d = self.camera_distance
            self.scene.camera.set_projection(fov, aspect, d * 1e-3, d * 1e3,
                                              o3d.visualization.rendering.Camera.FovType.Vertical)
        else:
            # Orthographic - use distance to set view volume
            ortho_scale = self.camera_distance * 0.5
            self.scene.camera.set_projection(
                o3d.visualization.rendering.Camera.Projection.Ortho,
                -ortho_scale * aspect, ortho_scale * aspect,
                -ortho_scale, ortho_scale,
                near, far)

        self._dirty.clear('camera')

    def resize(self, width, height):
        """Resize renderer by creating a new one (the old one is freed; see _initialize_renderer)."""
        if width == self.width and height == self.height:
            return True

        # Validate dimensions
        if width < 10 or height < 10 or width > 4096 or height > 4096:
            self.log.warning(f"Resize rejected: invalid dimensions {width}x{height}")
            return False

        old_width, old_height = self.width, self.height
        self.width = width
        self.height = height

        # Save current state (frame_manager persists through resize)
        old_cloud = self.cloud
        old_camera = (self.camera_distance, self.camera_azimuth,
                      self.camera_elevation, self.camera_center.copy())

        try:
            if not self._initialize_renderer():
                self.log.error(f"Resize failed {old_width}x{old_height} -> {width}x{height}")
                self.width, self.height = old_width, old_height
                return False

            # Restore camera state
            self.camera_distance, self.camera_azimuth, self.camera_elevation, self.camera_center = old_camera

            # Restore point cloud if we had one
            if old_cloud is not None:
                self.cloud = old_cloud
                self.scene.add_geometry("cloud", self.cloud, self.material)
            
            # Note: frame_manager persists through resize, no need to restore

            # Mark camera dirty so next render updates projection with new aspect ratio
            self._dirty.set_dirty('camera')
            # Mark field dirty so they get rebuilt if enabled
            if self.show_field:
                self._dirty.set_dirty('field')
            # Mark rendering dirty so settings are reapplied to new renderer
            self._dirty.set_dirty('rendering')
            return True

        except Exception as e:
            self.log.exception(f"Resize failed: {e}")
            self.width, self.height = old_width, old_height
            return False

    def set_points(self, xyz, colors=None, field=None):
        """Set point cloud data.

        Args:
            xyz: Nx3 array of point positions
            colors: Nx3 array of RGB colors (0-1 range) or
             dict(str, Nx3 array of RGB colors), optional
            field: Nx3 array of field vectors, or dict[str, Nx3 array]; optional.
                Dict form is forward-compatible with named fields routed from ds generation.
                Single array is treated as {'default': field}.
        """
        if self.scene is None:
            return False

        # Build named-field dict (accept ndarray for back-compat, dict for forward-compat).
        # A bare ndarray is wrapped as {'force': arr} — the stored model output vector field.
        if isinstance(field, dict):
            field_dict = dict(field)
        elif field is not None:
            field_dict = {'force': field}
        else:
            field_dict = {}

        # 'swap' point modifier: render the stored field as positions and the original
        # positions as the arrows (literal swap of coords ↔ field values). Field selector
        # is bypassed in this mode — the original xyz becomes the rendered arrows.
        if self.point_modifier_mode == 'swap' and 'force' in field_dict:
            swapped_xyz = np.asarray(field_dict['force'])
            active_field = xyz
            xyz = swapped_xyz
        else:
            # Add computed link fields from positions if maps are available
            if self._next_layer_map is not None:
                field_dict['link_layers'] = xyz[self._next_layer_map] - xyz
            if self._next_seq_map is not None:
                field_dict['link_sequence'] = xyz[self._next_seq_map] - xyz
            # `force_max1`: per-head max-norm = 1 normalization of the stored
            # field. The frame's 3rd field component is the complementary-depth
            # norm `uvz`, so |[u, v, uvz]| equals the full Nd norm of `f` —
            # rotation-invariant under datatour, hence the same scale factor
            # falls out of every frame (no cross-frame caching needed).
            if 'force' in field_dict:
                f = np.asarray(field_dict['force'])
                norms = np.linalg.norm(f, axis=1)
                max_norm = float(norms.max()) if norms.size else 0.0
                if max_norm > 0:
                    field_dict['force_max1'] = f / max_norm
            # Select active field by modifier mode; fall back to first available if key missing
            active_field = field_dict.get(self.field_modifier_mode)
            if active_field is None and field_dict:
                active_field = next(iter(field_dict.values()))

        # Compute per-point layer-0 offset on xyz before masking
        offset_xyz = None
        if self.point_modifier_mode == 'sub_layer0' and self._layer0_map is not None:
            offset_xyz = xyz[self._layer0_map]

        # Apply point mask (subset to visible indices)
        m = self._point_mask
        if m is not None:
            xyz = xyz[m]
            if colors is not None:
                colors = {k: v[m] for k, v in colors.items()} if isinstance(colors, dict) else colors[m]
            if active_field is not None:
                active_field = active_field[m]
            if offset_xyz is not None:
                offset_xyz = offset_xyz[m]

        if offset_xyz is not None:
            xyz = xyz - offset_xyz

        # Stereo parallax: depth-dependent horizontal shift, opposite per eye.
        # Applied to the base xyz so field arrows (built from cloud.points) follow.
        if self.parallax_eye != 0 and self.parallax_scale != 0.0:
            xyz = xyz.copy()
            xyz[:, 0] = xyz[:, 0] + self.parallax_eye * self.parallax_scale * (xyz[:, 2] - self.parallax_z0)

        try:
            selected_colors = None
            if colors is not None:
                if isinstance(colors, dict):
                    selected_colors = colors.get(self.color_mode, None)
                else:
                    self.log.warning(f"Colors provided as array, ignoring color_mode '{self.color_mode}'. type={type(colors)}")
                    selected_colors = colors
            if selected_colors is None:
                self.log.warning(f"Colors not provided")
                selected_colors = np.ones((len(xyz), 3)) * 0.8

            cloud = o3d.t.geometry.PointCloud()
            cloud.point.positions = o3d.core.Tensor(np.ascontiguousarray(xyz, dtype=np.float32))
            cloud.point.colors = o3d.core.Tensor(np.ascontiguousarray(selected_colors, dtype=np.float32))

            # Same point count: rewrite the existing GPU vertex buffers in place (~10x faster at 1M
            # points than re-adding). Otherwise (first load, mask/subset change) re-add the geometry.
            if (self.cloud is not None and len(self.cloud.point.positions) == len(xyz)
                    and self.scene.has_geometry("cloud")):
                Scene = o3d.visualization.rendering.Scene
                self.scene.scene.update_geometry(
                    "cloud", cloud, Scene.UPDATE_POINTS_FLAG | Scene.UPDATE_COLORS_FLAG)
            else:
                if self.cloud is not None:
                    self.scene.remove_geometry("cloud")
                self.scene.add_geometry("cloud", cloud, self.material)
            # Filament uploads straight from the tensors' memory, asynchronously (no copy):
            # keep them alive until the next render has consumed them, or the head crashes.
            self._pending_uploads.append(cloud)
            self.cloud = cloud
            self._cloud_field = None if active_field is None else np.asarray(active_field)

            self._update_camera()

            return True

        except Exception as e:
            self.log.exception(f"set_points error: {e}")
            return False

    def set_camera(self, distance=None, azimuth=None, elevation=None, center=None, apply_now=False):
        """Set camera parameters.

        By default, camera is stored but not applied to Open3D until render.
        Set apply_now=True to apply immediately (e.g., after resize).
        """
        if distance is not None:
            self.camera_distance = float(distance)
        if azimuth is not None:
            self.camera_azimuth = float(azimuth)
        if elevation is not None:
            # Clip elevation to avoid gimbal lock at poles
            elev = float(elevation)
            elev = np.clip(elev, -89.999, 89.999)
            self.camera_elevation = elev

        if center is not None:
            self.camera_center = np.array(center, dtype=np.float64)

        self._dirty.set_dirty('camera')
        if apply_now:
            self._update_camera()

        return True

    def set_background(self, r, g, b):
        """Set background color."""
        self.background_color = [float(r), float(g), float(b), 1.0]
        if self.scene:
            self.scene.set_background(self.background_color)
        return True

    def set_point_size(self, size):
        """Set point size."""
        self.point_size = float(size)
        if self.material:
            self.material.point_size = self.point_size
            if self.cloud is not None:
                self.scene.remove_geometry("cloud")
                self.scene.add_geometry("cloud", self.cloud, self.material)
        return True

    def set_projection(self, perspective=True):
        """Set camera projection mode (perspective or orthographic)."""
        self.is_perspective = perspective
        self._dirty.set_dirty('camera')  # Will update on next render
        return True

    def _update_field_line_set(self):
        """Create/update LineSet for field vectors visualization."""

        if self.scene is None:
            return

        # Remove existing fields geometry if present
        if self.field_line_set is not None:
            try:
                self.scene.remove_geometry("normals")
            except:
                pass
            self.field_line_set = None

        if not self.show_field or self.cloud is None:
            self._dirty.clear('field')
            return

        if self._cloud_field is None:
            self.log.info("Field visualization requested but no field data available")
            self._dirty.clear('field')
            return

        try:
            points = self.cloud.point.positions.numpy()
            fields = self._cloud_field

            if len(points) == 0 or len(fields) == 0:
                self._dirty.clear('field')
                return

            # Create line endpoints: from point to point + field * size
            n_points = len(points)
            endpoints = points + fields * self.field_scale
            # Stereo parallax: `points` are already shifted by their own depth (set_points), so
            # the tip only needs the extra shift for the arrow's rendered depth change (after scale).
            if self.parallax_eye != 0 and self.parallax_scale != 0.0:
                endpoints[:, 0] += self.parallax_eye * self.parallax_scale * fields[:, 2] * self.field_scale

            # Build LineSet
            all_points = np.vstack([points, endpoints])
            lines = np.array([[i, i + n_points] for i in range(n_points)])

            self.field_line_set = o3d.geometry.LineSet()
            self.field_line_set.points = o3d.utility.Vector3dVector(all_points)
            self.field_line_set.lines = o3d.utility.Vector2iVector(lines)

            # Set color (uniform grayscale)
            gray = self.field_color
            colors = np.full((len(lines), 3), gray)
            self.field_line_set.colors = o3d.utility.Vector3dVector(colors)

            # Add to scene
            self.scene.add_geometry("normals", self.field_line_set,
                                    self.field_material)
            self._dirty.clear('field')

        except Exception as e:
            self.log.exception(f"Failed to create field LineSet: {e}")
            self._dirty.clear('field')

    def _apply_rendering_settings(self):
        """Apply rendering settings to the View object."""
        if self.renderer is None or self.scene is None:
            return

        try:
            view = self.renderer.scene.view

            # MSAA
            view.set_sample_count(self.msaa_samples)

            # Antialiasing (post-process)
            view.set_antialiasing(self.antialiasing, self.aa_temporal)

            # Ambient Occlusion
            view.set_ambient_occlusion(self.ambient_occlusion, self.ao_ssct)

            # Post Processing
            view.set_post_processing(self.post_processing)

            # Shadowing
            shadow_type = o3d.visualization.rendering.View.ShadowType.PCF
            if self.shadow_type == 'VSM':
                shadow_type = o3d.visualization.rendering.View.ShadowType.VSM
            view.set_shadowing(self.shadowing, shadow_type)

            self._dirty.clear('rendering')
            self.log.info(f"Rendering settings applied:"
                          f" MSAA={self.msaa_samples},"
                          f" AA={self.antialiasing}")

        except Exception as e:
            self.log.exception(f"Failed to apply rendering settings: {e}")
            self._dirty.clear('rendering')

    def _query_point_at(self, x, y):
        """
        Query point index at (x, y) by rendering an ID map.

        Returns point index or -1 if no point at that location.
        ID map is only rendered on this specific request, not during field rendering.
        All rendering settings are restored after the ID map render via try/finally.
        """
        if self.renderer is None or self.cloud is None:
            return -1

        n_points = len(self.cloud.point.positions)
        if n_points == 0:
            return -1

        # When mask is active, encode original dataset indices (not local 0..n-1)
        # so QUERY_POINT returns the original point index, not the masked subset index.
        id_indices = self._point_mask.astype(np.uint32) if self._point_mask is not None \
            else np.arange(n_points, dtype=np.uint32)

        img_array = None
        try:
            # Create ID colors: encode index into RGB (24 bits = 16M points max)
            # index -> R,G,B where index = R + G*256 + B*256*256
            indices = id_indices
            r = (indices & 0xFF) / 255.0
            g = ((indices >> 8) & 0xFF) / 255.0
            b = ((indices >> 16) & 0xFF) / 255.0
            id_colors = np.stack([r, g, b], axis=1).astype(np.float32)

            # Create ID point cloud (rendered and removed below, while id_cloud is alive)
            id_cloud = o3d.t.geometry.PointCloud()
            id_cloud.point.positions = self.cloud.point.positions
            id_cloud.point.colors = o3d.core.Tensor(id_colors)

            # Create unlit material for ID rendering
            id_material = o3d.visualization.rendering.MaterialRecord()
            id_material.shader = "defaultUnlit"
            id_material.point_size = self.point_size

            # Temporarily replace geometry
            self.scene.remove_geometry("cloud")
            if self.field_line_set is not None:
                try:
                    self.scene.remove_geometry("normals")
                except RuntimeError:
                    pass  # Geometry may not exist
            self.scene.add_geometry("id_cloud", id_cloud, id_material)

            # Disable post-processing for accurate ID lookup
            view = self.renderer.scene.view
            view.set_post_processing(False)
            view.set_antialiasing(False)
            view.set_sample_count(1)

            # Use distinct background for ID map (white = 0xFFFFFF, won't match valid indices)
            self.scene.set_background([1.0, 1.0, 1.0, 1.0])

            # Ensure camera is up to date
            self._update_camera()

            # Render ID map (an all-zero dropped frame would decode as point 0 everywhere)
            img_array = self._render_image(fallback=False)  # None if every attempt was all-zero

        except Exception as e:
            self.log.exception(f"Query point failed during ID render: {e}")

        finally:
            # ALWAYS restore original geometry and settings
            try:
                self.scene.remove_geometry("id_cloud")
            except RuntimeError:
                pass  # Geometry may not exist
            try:
                self.scene.add_geometry("cloud", self.cloud, self.material)
            except RuntimeError:
                pass  # May fail if cloud is None
            if self.field_line_set is not None and self.show_field:
                try:
                    self.scene.add_geometry("normals", self.field_line_set, self.field_material)
                except RuntimeError:
                    pass  # Geometry may already exist

            self.scene.set_background(self.background_color)

            # Restore rendering settings
            self._dirty.set_dirty('rendering')
            self._apply_rendering_settings()

        # Process the captured image (None: failed / dropped ID render -> no point, never "point 0")
        if img_array is None:
            return -1

        # Sample pixel at (x, y)
        if 0 <= y < img_array.shape[0] and 0 <= x < img_array.shape[1]:
            pixel = img_array[y, x]
            # Decode RGB to index
            r_val = int(round(pixel[0]))
            g_val = int(round(pixel[1]))
            b_val = int(round(pixel[2]))
            point_idx = r_val + (g_val << 8) + (b_val << 16)

            # Check if this is a valid point (background would be ~0 or high indices)
            bg = self.background_color
            bg_r, bg_g, bg_b = int(bg[0]*255), int(bg[1]*255), int(bg[2]*255)
            if r_val == bg_r and g_val == bg_g and b_val == bg_b:
                return -1  # Hit background

            if self._point_mask is not None:
                valid = point_idx in set(self._point_mask.tolist())
            else:
                valid = point_idx < n_points
            if valid:
                self.log.info(f"Query ({x},{y}): pixel=({r_val},{g_val},{b_val}) -> index={point_idx}")
                return point_idx
            else:
                self.log.info(f"Query ({x},{y}): invalid index {point_idx}")
                return -1
        else:
            self.log.warning(f"Query ({x},{y}) out of bounds for {img_array.shape}")
            return -1

    def render(self, force=False):
        """Render and return image as numpy array.

        Uses timing-based throttling: skips render probabilistically if
        time since last render < average render time.

        Args:
            force: If True, always render (ignore throttling)

        Returns:
            (img_array, render_ms, was_cached) or None
        """
        if self.renderer is None:
            self.log.warning("render() called but renderer is None")
            return None

        self._render_total += 1
        now = time.perf_counter()
        time_since_last = (now - self._last_render_time) * 1000 if self._last_render_time > 0 else 1000

        # Calculate average render time
        avg_render_time = sum(self._render_times) / len(self._render_times) if self._render_times else 50.0
        std_render_time = np.std(self._render_times) if self._render_times else 0.25*avg_render_time
        std_render_time = max(std_render_time, 0.1*avg_render_time)  # Cap std to 10% of avg


        # Throttling: skip if time_since_last < avg_render_time (with probability)
        if not force and self._cached_render is not None:
            delta = (time_since_last - avg_render_time*1.1) / std_render_time
            # compare nomal eps: is eps < delta - then
            eps = random.normalvariate(0, 1)  # Standard normal
            if eps > delta:
                img, cached_ms = self._cached_render
                return img, 0.0, True  # Return cached

        # Apply deferred updates
        t0 = time.perf_counter()

        if self._dirty.is_dirty('frame') and self.frame_manager:
            frame = self.frame_manager.current_frame
            if frame:
                self.set_points(frame.xyz, frame.colors, frame.field)
            self._dirty.clear('frame')
            self._dirty.set_dirty('field')  # Need to rebuild field for new frame

        if self._dirty.is_dirty('field'):
            self._update_field_line_set()

        if self._dirty.is_dirty('rendering'):
            self._apply_rendering_settings()

        if self._dirty.is_dirty('camera'):
            self._update_camera()

        # Actual render
        img_array = self._render_image()
        t1 = time.perf_counter()
        render_ms = (t1 - t0) * 1000

        # Track render time
        self._render_times.append(render_ms)
        if len(self._render_times) > self._render_times_max:
            self._render_times.pop(0)

        # Cache the result
        self._cached_render = (img_array.copy(), render_ms)
        self._last_render_time = t1

        return img_array, render_ms, False

    _MAX_DROPPED_FRAME_RETRIES = 7

    def _render_image(self, fallback=True):
        """render_to_image() as a numpy array, re-rendering dropped frames.

        TEMPORARY workaround for an Open3D bug (to be reported upstream): up to 7 re-renders of an
        all-zero image; if all fail, returns the last valid image (fallback=True, display) or None
        (fallback=False, e.g. the point-picking ID map, where a stale image would give wrong points).

        Open3D 0.20 (Filament 1.76, Vulkan backend) sometimes returns an all-zero image: the first
        render after a large geometry change (1M points), more often the longer the gap between the change
        and the render (>~20 ms: almost always). Small clouds and unchanged scenes never do it. The data is
        already on the GPU - waiting makes it worse; an immediate re-render returns the correct, new frame.
        Suspected race in Filament's Vulkan readPixels (own command buffer + queue submit) vs. the freshly
        created headless swapchain Open3D makes per render_to_image. Probes: docs/profiling.md.
        Measured (RTX 5090, Windows): usually 1 retry; up to 16 with 1M points + field arrows.
        A legitimately all-zero image (black background, nothing visible) costs 7 extra renders.
        """
        img = np.array(self.renderer.render_to_image())   # copy: owned by us, safe to cache
        retries = 0
        while not img.any() and retries < self._MAX_DROPPED_FRAME_RETRIES:
            retries += 1
            img = np.array(self.renderer.render_to_image())
        self._pending_uploads.clear()   # render_to_image waits for the GPU: uploads are done
        if img.any():
            if retries:
                self._dropped_frames += 1
                self.log.debug(f"Dropped frame re-rendered ({retries} retries, total {self._dropped_frames})")
            if fallback:
                self._last_good_image = img
            return img
        self._failed_frames += 1
        last = self._last_good_image
        if fallback and last is not None and last.shape == img.shape:
            self.log.warning(f"Render still all-zero after {retries} retries: showing last valid image "
                             f"(total {self._failed_frames})")
            return last.copy()
        self.log.warning(f"Render still all-zero after {retries} retries (total {self._failed_frames})")
        return img if fallback else None

    def _send(self, msg_dict):
        """Send message with client_id."""
        msg_dict['client_id'] = self.client_id
        self.socket.send_json(msg_dict)

    def _register_command_handlers(self):
        """Register all command handlers with the dispatcher."""
        self._dispatcher.register('LOAD_FRAMES_FILE', self._cmd_load_frames_file)
        self._dispatcher.register('SET_FRAME_INDEX', self._cmd_set_frame_index)
        self._dispatcher.register('SET_CAMERA', self._cmd_set_camera)
        self._dispatcher.register('SET_BACKGROUND', self._cmd_set_background)
        self._dispatcher.register('SET_POINT_SIZE', self._cmd_set_point_size)
        self._dispatcher.register('SET_PROJECTION', self._cmd_set_projection)
        self._dispatcher.register('SET_SHOW_FIELD', self._cmd_set_show_field)
        self._dispatcher.register('SET_FIELD_SCALE', self._cmd_set_field_scale)
        self._dispatcher.register('SET_FIELD_COLOR', self._cmd_set_field_color)
        self._dispatcher.register('SET_FIELD_LINE_WIDTH', self._cmd_set_field_line_width)
        self._dispatcher.register('SET_COLOR_MODE', self._cmd_set_color_mode)
        self._dispatcher.register('SET_POINT_MODIFIER', self._cmd_set_point_modifier)
        self._dispatcher.register('SET_FIELD_MODIFIER', self._cmd_set_field_modifier)
        self._dispatcher.register('SET_PARALLAX', self._cmd_set_parallax)
        self._dispatcher.register('SET_PARALLAX_EYE', self._cmd_set_parallax_eye)
        self._dispatcher.register('SET_RENDERING', self._cmd_set_rendering)
        self._dispatcher.register('RESIZE', self._cmd_resize)
        self._dispatcher.register('RENDER', self._cmd_render)
        self._dispatcher.register('QUERY_POINT', self._cmd_query_point)
        self._dispatcher.register('SET_POINT_MASK', self._cmd_set_point_mask)
        self._dispatcher.register('QUIT', self._cmd_quit)
        self._dispatcher.register('PING', self._cmd_ping)

    # =========================================================================
    # Command Handlers
    # =========================================================================

    def _cmd_load_frames_file(self, request: Dict) -> Dict:
        """Load frames from pickle file (fast transfer via shared filesystem)."""
        relative_path = request.get('path', '')
        relative_path = relative_path.replace('\\', '/')
        file_path = Path(__file__).parent / relative_path
        try:
            frame_count = self.frame_manager.load_from_file(file_path)

            # Build layer-0, next-layer, and next-seq maps from nd.pkl (dataset dir is two levels up from frames file)
            nd_path = file_path.parent.parent / 'nd.pkl'
            self._layer0_map = None
            self._next_layer_map = None
            self._next_seq_map = None
            if nd_path.exists():
                with open(nd_path, 'rb') as f:
                    nd = pickle.load(f)
                labels = nd.get('labels', {})
                if 'layer_idx' in labels:
                    layer_idx = np.asarray(labels['layer_idx'])
                    layers_sorted = np.sort(np.unique(layer_idx))

                    # Layer-0 map: every point → its layer-0 counterpart
                    layer0_indices = np.where(layer_idx == 0)[0]
                    layer0_map = np.empty(len(layer_idx), dtype=np.intp)
                    for l in layers_sorted:
                        layer0_map[layer_idx == l] = layer0_indices
                    self._layer0_map = layer0_map

                    # Next-layer map: layer-l point → its layer-(l+1) counterpart
                    # Last layer maps to itself (zero displacement); same within-layer
                    # ordering assumption as _layer0_map.
                    next_layer_map = np.arange(len(layer_idx), dtype=np.intp)
                    for i in range(len(layers_sorted) - 1):
                        cur_l = layers_sorted[i]
                        next_l = layers_sorted[i + 1]
                        next_indices = np.where(layer_idx == next_l)[0]
                        cur_mask = (layer_idx == cur_l)
                        if cur_mask.sum() == len(next_indices):
                            next_layer_map[cur_mask] = next_indices
                    self._next_layer_map = next_layer_map

                if 'seq_pos' in labels:
                    # Next-seq map: seq-s point → its seq-(s+1) counterpart (within the
                    # same layer & sample). Last seq position maps to itself (zero
                    # displacement). Same within-seq ordering assumption: points sharing a
                    # seq_pos value are stored in matching (layer, sample) order across
                    # seq positions.
                    seq_pos = np.asarray(labels['seq_pos'])
                    seqs_sorted = np.sort(np.unique(seq_pos))
                    next_seq_map = np.arange(len(seq_pos), dtype=np.intp)
                    for i in range(len(seqs_sorted) - 1):
                        cur_s = seqs_sorted[i]
                        next_s = seqs_sorted[i + 1]
                        next_indices = np.where(seq_pos == next_s)[0]
                        cur_mask = (seq_pos == cur_s)
                        if cur_mask.sum() == len(next_indices):
                            next_seq_map[cur_mask] = next_indices
                    self._next_seq_map = next_seq_map

            # Set initial points from first frame
            frame = self.frame_manager.current_frame
            if frame:
                self.set_points(frame.xyz, frame.colors, frame.field)
            return {'ok': True, 'frame_count': frame_count}
        except Exception as e:
            self.log.exception(f"Failed to load frames: {e}")
            return {'ok': False, 'error': str(e)}

    def _cmd_set_frame_index(self, request: Dict) -> Dict:
        """Select which frame to display."""
        idx = request.get('index', 0)
        if self.frame_manager.set_index(idx):
            # Index changed - mark dirty for deferred update
            self._dirty.set_dirty('frame')
            self._dirty.set_dirty('camera')  # Will need to update camera if centered on data
            return {'ok': True}
        elif 0 <= idx < self.frame_manager.frame_count:
            # Index same as current - no change needed
            return {'ok': True}
        else:
            return {'ok': False, 'error': f'Frame index {idx} out of range (0-{self.frame_manager.frame_count-1})'}

    def _cmd_set_camera(self, request: Dict) -> Dict:
        """Set camera distance/azimuth/elevation/center."""
        ok = self.set_camera(
            distance=request.get('distance'),
            azimuth=request.get('azimuth'),
            elevation=request.get('elevation'),
            center=request.get('center')
        )
        return {'ok': ok}

    def _cmd_set_background(self, request: Dict) -> Dict:
        """Set background RGB color."""
        ok = self.set_background(
            request.get('r', 0.1),
            request.get('g', 0.1),
            request.get('b', 0.1)
        )
        return {'ok': ok}

    def _cmd_set_point_size(self, request: Dict) -> Dict:
        """Set point size."""
        ok = self.set_point_size(request.get('size', 5.0))
        return {'ok': ok}

    def _cmd_set_projection(self, request: Dict) -> Dict:
        """Toggle perspective/orthographic projection."""
        ok = self.set_projection(request.get('perspective', True))
        return {'ok': ok}

    def _cmd_set_show_field(self, request: Dict) -> Dict:
        """Toggle vector field display."""
        self.show_field = request.get('show', False)
        self._dirty.set_dirty('field')
        return {'ok': True}

    def _cmd_set_field_scale(self, request: Dict) -> Dict:
        """Set field vector line length."""
        self.field_scale = float(request.get('size', 0.1))
        if self.show_field:
            self._dirty.set_dirty('field')
        return {'ok': True}

    def _cmd_set_field_color(self, request: Dict) -> Dict:
        """Set field vector line color (grayscale)."""
        self.field_color = float(request.get('gray', 0.8))
        if self.show_field:
            self._dirty.set_dirty('field')
        return {'ok': True}

    def _cmd_set_field_line_width(self, request: Dict) -> Dict:
        """Set field vector line width."""
        self.field_line_width = float(request.get('width', 0.5))
        self.field_material.line_width = self.field_line_width
        if self.show_field:
            self._dirty.set_dirty('field')
        return {'ok': True}

    def _cmd_set_color_mode(self, request: Dict) -> Dict:
        """Switch color mode."""
        self.color_mode = request.get('color_mode', 'point_id')
        self.log.info(f"Color mode set to: {self.color_mode}")
        self._dirty.set_dirty('frame')
        return {'ok': True}

    def _cmd_set_point_modifier(self, request: Dict) -> Dict:
        """Switch point modifier mode (e.g. 'none', 'sub_layer0')."""
        self.point_modifier_mode = request.get('mode', 'none')
        self.log.info(f"Point modifier mode set to: {self.point_modifier_mode}")
        self._dirty.set_dirty('frame')
        return {'ok': True}

    def _cmd_set_parallax(self, request: Dict) -> Dict:
        """Set the stereo parallax scale (slider value, shared across views)."""
        self.parallax_scale = float(request.get('scale', 0.0))
        self._dirty.set_dirty('frame')
        return {'ok': True}

    def _cmd_set_parallax_eye(self, request: Dict) -> Dict:
        """Set this view's stereo eye: -1 left / +1 right / 0 off (normal)."""
        self.parallax_eye = int(request.get('eye', 0))
        self.log.info(f"Parallax eye set to: {self.parallax_eye}")
        self._dirty.set_dirty('frame')
        return {'ok': True}

    def _cmd_set_field_modifier(self, request: Dict) -> Dict:
        """Select which named/derived field is shown (e.g. 'force', 'link_layers', 'link_sequence')."""
        self.field_modifier_mode = request.get('mode', 'force')
        self.log.info(f"Field modifier mode set to: {self.field_modifier_mode}")
        self._dirty.set_dirty('frame')
        return {'ok': True}

    def _cmd_set_rendering(self, request: Dict) -> Dict:
        """Configure rendering options (MSAA, AA, AO, shadows, post-processing)."""
        self.msaa_samples = int(request.get('msaa', 1))
        self.antialiasing = request.get('antialiasing', False)
        self.aa_temporal = request.get('aa_temporal', False)
        self.ambient_occlusion = request.get('ambient_occlusion', False)
        self.ao_ssct = request.get('ao_ssct', False)
        self.post_processing = request.get('post_processing', True)
        self.shadowing = request.get('shadowing', False)
        self.shadow_type = request.get('shadow_type', 'PCF')
        self._dirty.set_dirty('rendering')
        return {'ok': True}

    def _cmd_resize(self, request: Dict) -> Dict:
        """Resize render buffer."""
        new_width = request.get('width', self.width)
        new_height = request.get('height', self.height)
        ok = self.resize(new_width, new_height)
        return {'ok': ok, 'width': self.width, 'height': self.height}

    def _cmd_render(self, request: Dict) -> Dict:
        """Request rendered image."""
        result = self.render()
        if result is not None:
            img, render_ms, is_cached = result
            self._cached_render = (img.copy(), render_ms)
            return {
                'ok': True,
                'shape': list(img.shape),
                'dtype': str(img.dtype),
                'render_ms': render_ms,
                'is_cached': is_cached,
                'image_bytes': img.tobytes().hex()
            }
        else:
            self.log.error("RENDER failed - result is None")
            return {'ok': False, 'error': 'Render returned None'}

    def _cmd_query_point(self, request: Dict) -> Dict:
        """Query point index at (x, y) via ID map render."""
        x = request.get('x', 0)
        y = request.get('y', 0)
        point_idx = self._query_point_at(x, y)
        return {'ok': True, 'point_index': point_idx, 'query_x': x, 'query_y': y}

    def _cmd_set_point_mask(self, request: Dict) -> Dict:
        """Set point visibility mask by index array."""
        raw = request.get('indices')
        if raw is None:
            self._point_mask = None
        else:
            self._point_mask = np.frombuffer(bytes.fromhex(raw), dtype=np.int32)
        self._dirty.set_dirty('frame')
        return {'ok': True}

    def _cmd_quit(self, request: Dict) -> Dict:
        """Shutdown client."""
        return {'ok': True, 'quit': True}

    def _cmd_ping(self, request: Dict) -> Dict:
        """Respond to ping."""
        return {'ok': True, 'msg': 'pong'}

    # =========================================================================
    # Command Dispatch
    # =========================================================================

    def _handle_command(self, request: Dict) -> Dict:
        """Handle a command from host using CommandDispatcher."""
        self._total_handled += 1
        return self._dispatcher.dispatch(request, client_id=self.client_id)

    def connect_and_run(self):
        """Connect to host and process commands."""
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.DEALER)

        # Set identity for ROUTER to identify us
        identity = f"head_renderer-{self.client_id}".encode()
        self.socket.setsockopt(zmq.IDENTITY, identity)

        server_addr = f"tcp://{self.host}:{self.port}"

        self.socket.setsockopt(zmq.SNDHWM, 0)  # No send high-water mark
        self.socket.setsockopt(zmq.RCVHWM, 0)  # No recv high-water mark

        # ZMTP heartbeats - detect hard crashes (no TCP FIN) within ~15s
        self.socket.setsockopt(zmq.HEARTBEAT_IVL,     _HEARTBEAT_IVL_MS)
        self.socket.setsockopt(zmq.HEARTBEAT_TIMEOUT, _HEARTBEAT_TIMEOUT_MS)
        self.socket.setsockopt(zmq.HEARTBEAT_TTL,     _HEARTBEAT_TIMEOUT_MS)

        # Socket monitor - detect normal disconnects near-instantly via TCP FIN
        monitor_addr = f"inproc://monitor-{self.client_id}"
        self.socket.monitor(monitor_addr, zmq.EVENT_CONNECTED | zmq.EVENT_DISCONNECTED)
        self._monitor_sock = self.context.socket(zmq.PAIR)
        self._monitor_sock.connect(monitor_addr)

        self.socket.connect(server_addr)

        # Register with host
        self._send({
            'type': 'REGISTER',
            'width': self.width,
            'height': self.height
        })

        self.log.info("Connected")

        # Main loop
        running = True
        self._last_recv_time = time.perf_counter()
        self._disconnect_at = None  # set to perf_counter() on disconnect, None when connected

        while running:
            try:
                # Check socket monitor for server disconnect / reconnect events
                while self._monitor_sock.poll(0):
                    evt = recv_monitor_message(self._monitor_sock)
                    if evt['event'] == zmq.EVENT_DISCONNECTED:
                        self._disconnect_at = time.perf_counter()
                        self.log.warning("Server disconnected (TCP closed)")
                    elif evt['event'] == zmq.EVENT_CONNECTED:
                        if self._disconnect_at is not None:
                            self.log.info("Reconnected to server, resetting watchdog")
                        self._disconnect_at = None

                # Exit if disconnected and grace period expired
                if self._disconnect_at is not None:
                    if time.perf_counter() - self._disconnect_at > _RECONNECT_GRACE_S:
                        self.log.warning(f"Server gone for >{_RECONNECT_GRACE_S:.0f}s, exiting")
                        running = False
                        break

                # Wait for command from host
                if self.socket.poll(1000):  # 1s timeout
                    recv_time = time.perf_counter()
                    message = self.socket.recv_json()
                    cmd = message.get('cmd', 'UNKNOWN')
                    self.total_received += 1
                    self._cmd_counts[cmd] = self._cmd_counts.get(cmd, 0) + 1

                    # Estimate queue based on timing between receives
                    # time between receives in ms
                    interval_ms = (recv_time - self._last_recv_time) * 1000
                    self._last_recv_time = recv_time

                    response = self._handle_command(message)
                    self._send(response)
                    self.total_sent += 1

                    # Log queue stats periodically (every 2 seconds)
                    now = time.time()
                    if now - self._last_log_time >= 2.0:
                        self._log_queue_stats()
                        self._last_log_time = now

                    if response.get('quit'):
                        running = False

                    proc_end_time = time.perf_counter()
                    # interval between processing occupancy - time taken to process command offset by recv interval
                    interval_ms = (proc_end_time - recv_time) * 1000 - interval_ms
                    self._recv_intervals.append(interval_ms)
                    if len(self._recv_intervals) > self._recv_intervals_max:
                        self._recv_intervals.pop(0)

            except KeyboardInterrupt:
                self.log.info("Interrupted")
                break

            except Exception as e:
                self.log.exception(f"Error: {e}")

        self.shutdown()


    def _log_queue_stats(self):
        """Log queue statistics."""
        cmd_summary = ", ".join(f"{k}:{v}" for k, v in sorted(self._cmd_counts.items()))
        self.log.info(f"[CLI-Q] recv={self.total_received} sent={self.total_sent} cmds=[{cmd_summary}]")

    def shutdown(self):
        """Clean shutdown."""
        if hasattr(self, '_monitor_sock') and self._monitor_sock:
            self._monitor_sock.close()
            self._monitor_sock = None
        if self.socket:
            self.socket.close()
        if self.context:
            self.context.term()
        self.log.info("Shutdown complete")
        self._flush_logs()


def setup_logger(client_id):
    """Setup file logger for this client with immediate flushing."""
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"client_{client_id}.log"

    # Create logger
    logger = logging.getLogger(f"client_{client_id}")
    logger.setLevel(logging.DEBUG)

    # File handler with immediate flush (buffering=1 for line buffering)
    fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    fh.setLevel(logging.DEBUG)

    # Format with more detail for debugging
    formatter = logging.Formatter(
        '%(asctime)s.%(msecs)03d [CLIENT-%(name)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S'
    )
    fh.setFormatter(formatter)
    logger.addHandler(fh)  # file only; the host captures raw stdout/stderr in logs/client_<id>.out

    # Log the actual path being used
    logger.info(f"Logging to: {log_file}")

    return logger


def main():
    parser = argparse.ArgumentParser(description='Open3D ZMQ Render Client')
    parser.add_argument('--id', type=int, required=True, help='Client ID')
    parser.add_argument('--host', default=DEFAULT_HOST, help='Host address')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='Host port')
    parser.add_argument('--width', type=int, default=WIDTH, help='Initial render width')
    parser.add_argument('--height', type=int, default=HEIGHT, help='Initial render height')
    args = parser.parse_args()

    # Setup logging to file
    logger = setup_logger(args.id)

    logger.info("=" * 60)
    logger.info(f"Open3D ZMQ Render Client v{APP_VERSION} (ID: {args.id})")
    logger.info("=" * 60)
    logger.info(f"Open3D version: {o3d.__version__}")
    logger.info(f"Connecting to: {args.host}:{args.port}")
    logger.info(f"Render size: {args.width}x{args.height}")
    logger.info("")

    if not hasattr(o3d.visualization, 'rendering'):
        logger.error("o3d.visualization.rendering not available!")
        logger.info("Available in o3d.visualization:")
        for attr in dir(o3d.visualization):
            if not attr.startswith('_'):
                logger.info(f"  - {attr}")
        return

    logger.info("Creating client...")
    try:
        client = Open3DRenderClient(
            client_id=args.id,
            host=args.host,
            port=args.port,
            width=args.width,
            height=args.height,
            logger=logger
        )
        client.connect_and_run()
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        hard_exit(1)
    hard_exit(0)   # skip teardown: Open3D renderer destructor can crash

if __name__ == "__main__":
    main()
