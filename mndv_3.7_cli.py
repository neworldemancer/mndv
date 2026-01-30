"""
NDV Display - ZeroMQ Client Renderer for Open3D OffscreenRenderer.

Connects to Qt host on port 5555 and waits for rendering commands.
Each instance has an ID used for routing.

Usage (in WSL):
    pushd /mnt/d/development/Transformer_MSU_scripts
    uv run python mndv_cli.py --id 0
    popd

v3.7 - Client mode (connects to Qt host)
"""

import json
import time
import argparse
import logging
import numpy as np
import open3d as o3d
import zmq
import random

# Config
DEFAULT_HOST = "172.19.208.1"
DEFAULT_PORT = 5555
WIDTH = 800
HEIGHT = 600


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
        self.renderers_old = []
        self.scene = None
        self.material = None
        self.cloud = None

        # Frame storage - all frames loaded at once, index selects which to display
        self.frames = []  # List of (xyz, colors) tuples
        self.current_frame_idx = 0
        self._frame_dirty = False  # True when frame changed, geometry update deferred to render

        # Camera state
        self.camera_distance = 15.0
        self.camera_azimuth = 0.0
        self.camera_elevation = 30.0
        self.camera_center = np.array([0.0, 0.0, 0.0])

        # Settings
        self.background_color = [0.1, 0.1, 0.1, 1.0]
        self.point_size = 5.0
        self.is_perspective = True  # False for orthographic
        self.color_mode = 'point_id'

        # Normals visualization
        self.show_normals = False
        self.normal_size = 0.1  # Length of normal lines (multiplier)
        self.normal_color = 0.8  # Grayscale 0.0-1.0
        self.line_width = 0.5  # Width of normal lines
        self.normals_lineset = None  # LineSet geometry for normals
        self._normals_dirty = False  # True when normals need rebuild

        # Rendering settings (View options)
        self.msaa_samples = 1
        self.antialiasing = False
        self.aa_temporal = False
        self.ambient_occlusion = False
        self.ao_ssct = False
        self.post_processing = True
        self.shadowing = False
        self.shadow_type = 'PCF'
        self._rendering_dirty = False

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
        self._render_skips = 0
        self._render_total = 0

        # Camera is deferred - stored but not applied until render
        self._camera_dirty = False

        # queue monitoring
        self._recv_intervals_max = 20
        self._recv_intervals = []  # recent recv intervals in ms
        self._estimated_queue = 0  # estimated pending messages
        self._queue_history_max = 30
        self._queue_history = []  # history of estimated queue lengths
        self._drops_count = 0  # number of dropped commands
        self._total_handled = 0  # total commands handled

        self._initialize_renderer()

    def _initialize_renderer(self):
        """Initialize Open3D OffscreenRenderer.

        NOTE: Deleting OffscreenRenderer crashes Open3D, so old renderers are
        kept in renderers_old list. Small memory leak but acceptable for
        infrequent resizes.
        """
        import sys

        try:
            if self.renderer is not None:
                # Stash old renderer (deleting it crashes Open3D)
                self.scene = None
                self.cloud = None
                self.material = None
                self.normals_lineset = None
                self.normals_material = None
                self.renderers_old.append(self.renderer)
                self.renderer = None

            self.renderer = o3d.visualization.rendering.OffscreenRenderer(
                self.width, self.height
            )

            self.scene = self.renderer.scene
            self.scene.set_background(self.background_color)

            self.material = o3d.visualization.rendering.MaterialRecord()
            self.material.shader = "defaultUnlit"
            self.material.point_size = self.point_size

            # Material for normals LineSet
            self.normals_material = o3d.visualization.rendering.MaterialRecord()
            self.normals_material.shader = "unlitLine"
            self.normals_material.line_width = self.line_width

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
        if self.is_perspective:
            fov = 60.0  # Field of view in degrees
            near = 0.1
            far = 1000.0
            self.scene.camera.set_projection(fov, aspect, near, far,
                                              o3d.visualization.rendering.Camera.FovType.Vertical)
        else:
            # Orthographic - use distance to set view volume
            ortho_scale = self.camera_distance * 0.5
            self.scene.camera.set_projection(
                o3d.visualization.rendering.Camera.Projection.Ortho,
                -ortho_scale * aspect, ortho_scale * aspect,
                -ortho_scale, ortho_scale,
                0.1, 1000.0)

        self._camera_dirty = False

    def resize(self, width, height):
        """Resize renderer by creating new one (old is stashed, not deleted)."""
        if width == self.width and height == self.height:
            return True

        # Validate dimensions
        if width < 10 or height < 10 or width > 4096 or height > 4096:
            self.log.warning(f"Resize rejected: invalid dimensions {width}x{height}")
            return False

        old_width, old_height = self.width, self.height
        self.width = width
        self.height = height

        # Save current state
        old_cloud = self.cloud
        old_frames = self.frames
        old_frame_idx = self.current_frame_idx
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

            # Restore frames
            self.frames = old_frames
            self.current_frame_idx = old_frame_idx

            # Mark camera dirty so next render updates projection with new aspect ratio
            self._camera_dirty = True
            # Mark normals dirty so they get rebuilt if enabled
            if self.show_normals:
                self._normals_dirty = True
            return True

        except Exception as e:
            self.log.exception(f"Resize failed: {e}")
            self.width, self.height = old_width, old_height
            return False

    def set_points(self, xyz, colors=None, normals=None):
        """Set point cloud data.

        Args:
            xyz: Nx3 array of point positions
            colors: Nx3 array of RGB colors (0-1 range) or dict(str, Nx3 array of RGB colors), optional
            normals: Nx3 array of normal vectors, optional
        """
        if self.scene is None:
            return False

        try:
            if self.cloud is not None:
                self.scene.remove_geometry("cloud")

            self.cloud = o3d.geometry.PointCloud()
            self.cloud.points = o3d.utility.Vector3dVector(xyz)

            selected_colors = None
            if colors is not None:
                if isinstance(colors, dict):
                    selected_colors = colors.get(self.color_mode, None)
                    if selected_colors is not None:
                        self.log.info(f"Using color mode '{self.color_mode}' with colors shape: {selected_colors.shape if selected_colors is not None else 'None'}")
                else:
                    self.log.warning(f"Colors provided as array, ignoring color_mode '{self.color_mode}'. type={type(colors)}")
                    selected_colors = colors
            if selected_colors is None:
                self.log.warning(f"Colors not provided")
                selected_colors = np.ones((len(xyz), 3)) * 0.8

            self.cloud.colors = o3d.utility.Vector3dVector(selected_colors)

            if normals is not None:
                self.cloud.normals = o3d.utility.Vector3dVector(normals)

            self.scene.add_geometry("cloud", self.cloud, self.material)

            bbox = self.cloud.get_axis_aligned_bounding_box()
            self.camera_center = np.array(bbox.get_center())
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
            self.camera_elevation = float(np.clip(elevation, -89, 89))
        if center is not None:
            self.camera_center = np.array(center, dtype=np.float64)

        self._camera_dirty = True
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
        self._camera_dirty = True  # Will update on next render
        return True

    def _update_normals_lineset(self):
        """Create/update LineSet for normal vectors visualization.

        Normals must be provided in frame data - they are NOT auto-estimated.
        """
        if self.scene is None:
            return

        # Remove existing normals geometry if present
        if self.normals_lineset is not None:
            try:
                self.scene.remove_geometry("normals")
            except:
                pass
            self.normals_lineset = None

        if not self.show_normals or self.cloud is None:
            self._normals_dirty = False
            return

        # Normals must be provided in frame data
        if not self.cloud.has_normals():
            self._normals_dirty = False
            return

        try:
            points = np.asarray(self.cloud.points)
            normals = np.asarray(self.cloud.normals)

            if len(points) == 0 or len(normals) == 0:
                self._normals_dirty = False
                return

            # Create line endpoints: from point to point + normal * size
            n_points = len(points)
            endpoints = points + normals * self.normal_size

            # Build LineSet
            all_points = np.vstack([points, endpoints])
            lines = np.array([[i, i + n_points] for i in range(n_points)])

            self.normals_lineset = o3d.geometry.LineSet()
            self.normals_lineset.points = o3d.utility.Vector3dVector(all_points)
            self.normals_lineset.lines = o3d.utility.Vector2iVector(lines)

            # Set color (uniform grayscale)
            gray = self.normal_color
            colors = np.full((len(lines), 3), gray)
            self.normals_lineset.colors = o3d.utility.Vector3dVector(colors)

            # Add to scene
            self.scene.add_geometry("normals", self.normals_lineset, self.normals_material)
            self._normals_dirty = False

        except Exception as e:
            self.log.exception(f"Failed to create normals LineSet: {e}")
            self._normals_dirty = False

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

            self._rendering_dirty = False
            self.log.info(f"Rendering settings applied: MSAA={self.msaa_samples}, AA={self.antialiasing}")

        except Exception as e:
            self.log.exception(f"Failed to apply rendering settings: {e}")
            self._rendering_dirty = False

    def _query_point_at(self, x, y):
        """Query point index at (x, y) by rendering an ID map.

        Returns point index or -1 if no point at that location.
        ID map is only rendered on this specific request, not during normal rendering.
        All rendering settings are restored after the ID map render via try/finally.
        """
        if self.renderer is None or self.cloud is None:
            return -1

        points = np.asarray(self.cloud.points)
        n_points = len(points)
        if n_points == 0:
            return -1

        img_array = None
        try:
            # Create ID colors: encode index into RGB (24 bits = 16M points max)
            # index -> R,G,B where index = R + G*256 + B*256*256
            indices = np.arange(n_points, dtype=np.uint32)
            r = (indices & 0xFF) / 255.0
            g = ((indices >> 8) & 0xFF) / 255.0
            b = ((indices >> 16) & 0xFF) / 255.0
            id_colors = np.stack([r, g, b], axis=1)

            # Create ID point cloud
            id_cloud = o3d.geometry.PointCloud()
            id_cloud.points = self.cloud.points
            id_cloud.colors = o3d.utility.Vector3dVector(id_colors)

            # Create unlit material for ID rendering
            id_material = o3d.visualization.rendering.MaterialRecord()
            id_material.shader = "defaultUnlit"
            id_material.point_size = self.point_size

            # Temporarily replace geometry
            self.scene.remove_geometry("cloud")
            if self.normals_lineset is not None:
                try:
                    self.scene.remove_geometry("normals")
                except:
                    pass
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

            # Render ID map
            img = self.renderer.render_to_image()
            img_array = np.asarray(img).copy()  # Copy before restoring scene

        except Exception as e:
            self.log.exception(f"Query point failed during ID render: {e}")

        finally:
            # ALWAYS restore original geometry and settings
            try:
                self.scene.remove_geometry("id_cloud")
            except:
                pass
            try:
                self.scene.add_geometry("cloud", self.cloud, self.material)
            except:
                pass
            if self.normals_lineset is not None and self.show_normals:
                try:
                    self.scene.add_geometry("normals", self.normals_lineset, self.normals_material)
                except:
                    pass

            self.scene.set_background(self.background_color)

            # Restore rendering settings
            self._rendering_dirty = True
            self._apply_rendering_settings()

        # Process the captured image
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

            if point_idx < n_points:
                self.log.info(f"Query ({x},{y}): pixel=({r_val},{g_val},{b_val}) -> index={point_idx}")
                return point_idx
            else:
                self.log.info(f"Query ({x},{y}): invalid index {point_idx} >= {n_points}")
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
                self._render_skips += 1
                img, cached_ms = self._cached_render
                return img, 0.0, True  # Return cached

        # Apply deferred updates
        t0 = time.perf_counter()

        if self._frame_dirty and self.frames:
            frame = self.frames[self.current_frame_idx]
            # Support both (xyz, colors) and (xyz, colors, normals) formats
            if len(frame) == 2:
                xyz, colors = frame
                normals = None
            else:
                xyz, colors, normals = frame
            self.set_points(xyz, colors, normals)
            self._frame_dirty = False
            self._normals_dirty = True  # Need to rebuild normals for new frame

        if self._normals_dirty:
            self._update_normals_lineset()

        if self._rendering_dirty:
            self._apply_rendering_settings()

        if self._camera_dirty:
            self._update_camera()

        # Actual render
        img = self.renderer.render_to_image()
        t1 = time.perf_counter()

        img_array = np.asarray(img)
        render_ms = (t1 - t0) * 1000

        # Track render time
        self._render_times.append(render_ms)
        if len(self._render_times) > self._render_times_max:
            self._render_times.pop(0)

        # Cache the result
        self._cached_render = (img_array.copy(), render_ms)
        self._last_render_time = t1

        return img_array, render_ms, False

    def _send(self, msg_dict):
        """Send message with client_id."""
        msg_dict['client_id'] = self.client_id
        self.socket.send_json(msg_dict)

    def _handle_command(self, request, queue_len=0):
        """Handle a command from host.

        Implements adaptive load shedding: when queue is overloaded,
        expensive Open3D calls (SET_CAMERA, RENDER) may be skipped.
        """
        cmd = request.get('cmd', '').upper()
        response = {'ok': False, 'client_id': self.client_id}
        self._total_handled += 1

        if cmd == 'SET_POINTS':
            xyz = np.array(request.get('xyz', [])).reshape(-1, 3)
            colors = request.get('colors')
            if colors is not None:
                colors = np.array(colors).reshape(-1, 3)
            response['ok'] = self.set_points(xyz, colors)

        elif cmd == 'LOAD_FRAMES_FILE':
            # Load frames from pickle file (fast transfer via shared filesystem)
            # Frame format: list of (xyz, colors) or (xyz, colors, normals) tuples
            import pickle
            import os
            relative_path = request.get('path', '')
            script_dir = os.path.dirname(os.path.abspath(__file__))
            file_path = os.path.join(script_dir, relative_path)
            self.log.info(f"Loading frames from: {file_path}")
            try:
                with open(file_path, 'rb') as f:
                    self.frames = pickle.load(f)
                self.current_frame_idx = 0
                if self.frames:
                    frame = self.frames[0]
                    # Support both (xyz, colors) and (xyz, colors, normals) formats
                    if len(frame) == 2:
                        xyz, colors = frame
                        normals = None
                    else:
                        xyz, colors, normals = frame
                    self.set_points(xyz, colors, normals)
                self.log.info(f"Loaded {len(self.frames)} frames from file")
                response['ok'] = True
                response['frame_count'] = len(self.frames)
            except Exception as e:
                self.log.exception(f"Failed to load frames: {e}")
                response['ok'] = False
                response['error'] = str(e)

        elif cmd == 'SET_FRAME_INDEX':
            idx = request.get('index', 0)
            if 0 <= idx < len(self.frames):
                if idx != self.current_frame_idx:
                    self.current_frame_idx = idx
                    self._frame_dirty = True  # Geometry update deferred to render
                    self._camera_dirty = True  # Will need to update camera if centered on data
                response['ok'] = True
            else:
                response['ok'] = False
                response['error'] = f'Frame index {idx} out of range (0-{len(self.frames)-1})'

        elif cmd == 'SET_CAMERA':
            response['ok'] = self.set_camera(
                distance=request.get('distance'),
                azimuth=request.get('azimuth'),
                elevation=request.get('elevation'),
                center=request.get('center')
            )

        elif cmd == 'SET_BACKGROUND':
            response['ok'] = self.set_background(
                request.get('r', 0.1),
                request.get('g', 0.1),
                request.get('b', 0.1)
            )

        elif cmd == 'SET_POINT_SIZE':
            response['ok'] = self.set_point_size(request.get('size', 5.0))

        elif cmd == 'SET_PROJECTION':
            response['ok'] = self.set_projection(request.get('perspective', True))

        elif cmd == 'SET_SHOW_NORMALS':
            self.show_normals = request.get('show', False)
            self._normals_dirty = True
            response['ok'] = True

        elif cmd == 'SET_NORMAL_SIZE':
            self.normal_size = float(request.get('size', 0.1))
            if self.show_normals:
                self._normals_dirty = True
            response['ok'] = True

        elif cmd == 'SET_NORMAL_COLOR':
            self.normal_color = float(request.get('gray', 0.8))
            if self.show_normals:
                self._normals_dirty = True
            response['ok'] = True

        elif cmd == 'SET_LINE_WIDTH':
            self.line_width = float(request.get('width', 0.5))
            self.normals_material.line_width = self.line_width
            if self.show_normals:
                self._normals_dirty = True
            response['ok'] = True

        elif cmd == 'SET_COLOR_MODE':
            self.color_mode = request.get('color_mode', 'point_id')
            self.log.info(f"Color mode set to: {self.color_mode}")
            self._frame_dirty = True
            response['ok'] = True

        elif cmd == 'SET_RENDERING':
            self.msaa_samples = int(request.get('msaa', 1))
            self.antialiasing = request.get('antialiasing', False)
            self.aa_temporal = request.get('aa_temporal', False)
            self.ambient_occlusion = request.get('ambient_occlusion', False)
            self.ao_ssct = request.get('ao_ssct', False)
            self.post_processing = request.get('post_processing', True)
            self.shadowing = request.get('shadowing', False)
            self.shadow_type = request.get('shadow_type', 'PCF')
            self._rendering_dirty = True
            response['ok'] = True

        elif cmd == 'RESIZE':
            new_width = request.get('width', self.width)
            new_height = request.get('height', self.height)
            response['ok'] = self.resize(new_width, new_height)
            response['width'] = self.width
            response['height'] = self.height

        elif cmd == 'RENDER':
            result = self.render()
            if result is not None:
                img, render_ms, is_cached = result
                self._cached_render = (img.copy(), render_ms)
                response['ok'] = True
                response['shape'] = list(img.shape)
                response['dtype'] = str(img.dtype)
                response['render_ms'] = render_ms
                response['is_cached'] = is_cached
                response['image_bytes'] = img.tobytes().hex()
            else:
                self.log.error("RENDER failed - result is None")
            return response

        elif cmd == 'QUERY_POINT':
            x = request.get('x', 0)
            y = request.get('y', 0)
            point_idx = self._query_point_at(x, y)
            response['ok'] = True
            response['point_index'] = point_idx
            response['query_x'] = x
            response['query_y'] = y
            return response

        elif cmd == 'QUIT':
            response['ok'] = True
            response['quit'] = True

        elif cmd == 'PING':
            response['ok'] = True
            response['msg'] = 'pong'

        else:
            response['error'] = f'Unknown command: {cmd}'

        return response

    def connect_and_run(self):
        """Connect to host and process commands."""
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.DEALER)

        # Set identity for ROUTER to identify us
        identity = f"client-{self.client_id}".encode()
        self.socket.setsockopt(zmq.IDENTITY, identity)

        server_addr = f"tcp://{self.host}:{self.port}"

        self.socket.setsockopt(zmq.SNDHWM, 0)  # No send high-water mark
        self.socket.setsockopt(zmq.RCVHWM, 0)  # No recv high-water mark
        self.socket.connect(server_addr)
        self.socket.setsockopt(zmq.SNDHWM, 0)  # No send high-water mark
        self.socket.setsockopt(zmq.RCVHWM, 0)  # No recv high-water mark

        # Register with host
        self._send({
            'type': 'REGISTER',
            'client_id': self.client_id,
            'width': self.width,
            'height': self.height
        })

        self.log.info("Connected")

        # Main loop
        running = True
        self._last_recv_time = time.perf_counter()

        while running:
            try:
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

                    response = self._handle_command(message, self._estimated_queue)
                    self._send(response)
                    self.total_sent += 1

                    # Log queue stats periodically (every 2 seconds)
                    now = time.time()
                    if now - self._last_log_time >= 2.0:
                        self._log_queue_stats(self._estimated_queue)
                        self._last_log_time = now

                    if response.get('quit'):
                        running = False

                    proc_end_time = time.perf_counter()
                    # interval between processing occupancy - time taken to process command offset by recv interval
                    interval_ms = (proc_end_time - recv_time) * 1000 - interval_ms
                    self._recv_intervals.append(interval_ms)
                    if len(self._recv_intervals) > self._recv_intervals_max:
                        self._recv_intervals.pop(0)

                    # Estimate queue: if avg interval < 10ms, queue is growing
                    avg_interval = sum(self._recv_intervals) / len(self._recv_intervals) if self._recv_intervals else 100
                    self._estimated_queue = 0
                    self._update_queue_history(self._estimated_queue)

            except KeyboardInterrupt:
                self.log.info("Interrupted")
                break

            except Exception as e:
                self.log.exception(f"Error: {e}")


        self.shutdown()


    def _update_queue_history(self, queue_len):
        """Update queue length history for adaptive load shedding."""
        self._queue_history.append(queue_len)
        if len(self._queue_history) > self._queue_history_max:
            self._queue_history.pop(0)

    def _is_queue_growing(self):
        """Check if queue is growing (not reducing)."""
        if len(self._queue_history) < 3:
            return False
        # Compare recent avg vs older avg
        mid = len(self._queue_history) // 2
        old_avg = sum(self._queue_history[:mid]) / mid if mid > 0 else 0
        new_avg = sum(self._queue_history[mid:]) / (len(self._queue_history) - mid)
        return new_avg - old_avg # speed of growing or stable

    def _should_drop_command(self, queue_len):
        """Determine if we should drop expensive Open3D calls.

        Returns True with probability based on queue length.
        Drop probability: 0 if queue < 20, increases linearly up to 0.9 at queue >= 50
        """

        if queue_len < 20:
            return False

        queue_grow_rate = self._is_queue_growing()

        # Drop probability: (queue_len - 20) / 30, capped at 0.9
        drop_prob = min(0.9, (queue_len - 20) / 30.0*queue_grow_rate)
        return random.random() < drop_prob

    def _log_queue_stats(self, pending_msgs):
        """Log queue statistics."""
        cmd_summary = ", ".join(f"{k}:{v}" for k, v in sorted(self._cmd_counts.items()))
        drop_rate = (self._drops_count / self._total_handled * 100) if self._total_handled > 0 else 0
        self.log.info(f"[CLI-Q] recv={self.total_received} sent={self.total_sent} pending~={pending_msgs} drops={self._drops_count}({drop_rate:.1f}%) cmds=[{cmd_summary}]")

    def shutdown(self):
        """Clean shutdown."""
        if self.socket:
            self.socket.close()
        if self.context:
            self.context.term()
        self.log.info("Shutdown complete")
        self._flush_logs()


def setup_logger(client_id):
    """Setup file logger for this client with immediate flushing."""
    # Use absolute path accessible from both WSL and Windows
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_file = os.path.join(script_dir, f"log_cl_{client_id}.log")

    # Create logger
    logger = logging.getLogger(f"client_{client_id}")
    logger.setLevel(logging.DEBUG)

    # File handler with immediate flush (buffering=1 for line buffering)
    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.DEBUG)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)

    # Format with more detail for debugging
    formatter = logging.Formatter(
        '%(asctime)s.%(msecs)03d [CLIENT-%(name)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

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
    logger.info(f"Open3D ZMQ Render Client v3.6 (ID: {args.id})")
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


if __name__ == "__main__":
    main()
