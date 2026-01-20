"""
ZeroMQ Client Renderer for Open3D OffscreenRenderer.

Connects to Qt host on port 5555 and waits for rendering commands.
Each instance has an ID used for routing.

Usage (in WSL):
    pushd /mnt/d/development/Transformer_MSU_scripts
    uv run python vis_v3.6.cli_zmq.py --id 0
    popd

v3.6.cli_zmq - Client mode (connects to Qt host)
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

        # Camera state
        self.camera_distance = 15.0
        self.camera_azimuth = 0.0
        self.camera_elevation = 30.0
        self.camera_center = np.array([0.0, 0.0, 0.0])

        # Settings
        self.background_color = [0.1, 0.1, 0.1, 1.0]
        self.point_size = 5.0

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

        self.log.info(f"=== _initialize_renderer {self.width}x{self.height} ===")
        self._flush_logs()

        try:
            if self.renderer is not None:
                # Stash old renderer (deleting it crashes Open3D)
                self.log.info(f"  Stashing old renderer (total: {len(self.renderers_old) + 1})")
                self.scene = None
                self.cloud = None
                self.material = None
                self.renderers_old.append(self.renderer)
                self.renderer = None
                self._flush_logs()

            # Create new renderer
            self.log.info("  Creating new OffscreenRenderer...")
            self._flush_logs()

            self.renderer = o3d.visualization.rendering.OffscreenRenderer(
                self.width, self.height
            )

            self.scene = self.renderer.scene
            self.scene.set_background(self.background_color)

            self.material = o3d.visualization.rendering.MaterialRecord()
            self.material.shader = "defaultUnlit"
            self.material.point_size = self.point_size

            self.log.info(f"=== _initialize_renderer SUCCESS {self.width}x{self.height} ===")
            self._flush_logs()
            return True

        except Exception as e:
            self.log.exception(f"=== _initialize_renderer FAILED: {e} ===")
            sys.stdout.flush()
            self._flush_logs()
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

    def resize(self, width, height):
        """Resize renderer by creating new one (old is stashed, not deleted)."""
        if width == self.width and height == self.height:
            return True

        # Validate dimensions
        if width < 10 or height < 10 or width > 4096 or height > 4096:
            self.log.warning(f"Resize rejected: invalid dimensions {width}x{height}")
            return False

        self.log.info(f"=== resize {self.width}x{self.height} -> {width}x{height} ===")
        self._flush_logs()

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
                self.log.error("  resize failed: _initialize_renderer() returned False")
                self.width, self.height = old_width, old_height
                return False

            # Restore camera state
            self.camera_distance, self.camera_azimuth, self.camera_elevation, self.camera_center = old_camera

            # Restore point cloud if we had one
            if old_cloud is not None:
                self.cloud = old_cloud
                self.scene.add_geometry("cloud", self.cloud, self.material)
                self._update_camera()

            # Restore frames
            self.frames = old_frames
            self.current_frame_idx = old_frame_idx

            self.log.info(f"=== resize SUCCESS {self.width}x{self.height} ===")
            self._flush_logs()
            return True

        except Exception as e:
            self.log.exception(f"=== resize FAILED: {e} ===")
            self._flush_logs()
            self.width, self.height = old_width, old_height
            return False

    def set_points(self, xyz, colors=None):
        """Set point cloud data."""
        if self.scene is None:
            return False

        try:
            if self.cloud is not None:
                self.scene.remove_geometry("cloud")

            self.cloud = o3d.geometry.PointCloud()
            self.cloud.points = o3d.utility.Vector3dVector(xyz)

            if colors is not None:
                self.cloud.colors = o3d.utility.Vector3dVector(colors)
            else:
                self.cloud.colors = o3d.utility.Vector3dVector(
                    np.ones((len(xyz), 3)) * 0.8
                )

            self.scene.add_geometry("cloud", self.cloud, self.material)

            bbox = self.cloud.get_axis_aligned_bounding_box()
            self.camera_center = np.array(bbox.get_center())
            self._update_camera()

            self.log.info(f"Set {len(xyz)} points")
            return True

        except Exception as e:
            self.log.exception(f"set_points error: {e}")
            return False

    def set_camera(self, distance=None, azimuth=None, elevation=None, apply_now=False):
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

        self._camera_dirty = True
        if apply_now:
            self._update_camera()
            self._camera_dirty = False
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

        # Throttling: skip if time_since_last < avg_render_time (with probability)
        if not force and self._cached_render is not None:
            if time_since_last < avg_render_time:
                # Skip probability increases as time_since_last decreases relative to avg
                skip_prob = 1.0 - (time_since_last / avg_render_time)
                if random.random() < skip_prob:
                    self._render_skips += 1
                    self.log.debug(f"SKIP render (time={time_since_last:.1f}ms < avg={avg_render_time:.1f}ms, prob={skip_prob:.2f})")
                    img, cached_ms = self._cached_render
                    return img, 0.0, True  # Return cached, 0ms indicates cached

        # Apply deferred camera update
        if self._camera_dirty:
            self._update_camera()
            self._camera_dirty = False

        # Actual render
        t0 = time.perf_counter()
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

        self.log.debug(f"Rendered {img_array.shape} in {render_ms:.1f}ms (avg={avg_render_time:.1f}ms)")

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

        # Check if we should drop expensive commands
        should_drop = self._should_drop_command(queue_len)

        if cmd == 'SET_POINTS':
            xyz = np.array(request.get('xyz', [])).reshape(-1, 3)
            colors = request.get('colors')
            if colors is not None:
                colors = np.array(colors).reshape(-1, 3)
            response['ok'] = self.set_points(xyz, colors)

        elif cmd == 'LOAD_FRAMES_FILE':
            # Load frames from pickle file (fast transfer via shared filesystem)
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
                    xyz, colors = self.frames[0]
                    self.set_points(xyz, colors)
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
                self.current_frame_idx = idx
                xyz, colors = self.frames[idx]
                response['ok'] = self.set_points(xyz, colors)
            else:
                response['ok'] = False
                response['error'] = f'Frame index {idx} out of range (0-{len(self.frames)-1})'

        elif cmd == 'SET_CAMERA':
            # Droppable command - skip actual Open3D call if overloaded
            if should_drop:
                self._drops_count += 1
                self.log.debug(f"DROPPED SET_CAMERA (queue={queue_len})")
                response['ok'] = True
                response['dropped'] = True
            else:
                response['ok'] = self.set_camera(
                    distance=request.get('distance'),
                    azimuth=request.get('azimuth'),
                    elevation=request.get('elevation')
                )

        elif cmd == 'SET_BACKGROUND':
            response['ok'] = self.set_background(
                request.get('r', 0.1),
                request.get('g', 0.1),
                request.get('b', 0.1)
            )

        elif cmd == 'SET_POINT_SIZE':
            response['ok'] = self.set_point_size(request.get('size', 5.0))

        elif cmd == 'RESIZE':
            new_width = request.get('width', self.width)
            new_height = request.get('height', self.height)
            response['ok'] = self.resize(new_width, new_height)
            response['width'] = self.width
            response['height'] = self.height

        elif cmd == 'RENDER':
            # Droppable command - return cached image if overloaded
            if should_drop and self._cached_render is not None:
                self._drops_count += 1
                self.log.debug(f"DROPPED RENDER (queue={queue_len}), returning cached")
                img, render_ms = self._cached_render
                response['ok'] = True
                response['shape'] = list(img.shape)
                response['dtype'] = str(img.dtype)
                response['render_ms'] = 0.0  # Indicate cached
                response['image_bytes'] = img.tobytes().hex()
                response['cached'] = True
            else:
                result = self.render()
                if result is not None:
                    img, render_ms, is_cached = result
                    self._cached_render = (img.copy(), render_ms)  # Cache it
                    response['ok'] = True
                    response['shape'] = list(img.shape)
                    response['dtype'] = str(img.dtype)
                    response['render_ms'] = render_ms
                    response['is_cached'] = is_cached
                    response['image_bytes'] = img.tobytes().hex()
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
        self.log.info(f"Connecting to {server_addr}...")
        self._flush_logs()

        self.socket.connect(server_addr)

        # Register with host
        self._send({
            'type': 'REGISTER',
            'width': self.width,
            'height': self.height
        })

        self.log.info("Connected and registered")
        self._flush_logs()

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

                    self.log.debug(f"Response sent: ok={response.get('ok')}")
                    self._flush_logs()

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
                    if avg_interval < 100:
                        # Messages arriving very fast - queue growing rapidly
                        self._estimated_queue = 2
                    elif avg_interval < 150:
                        # Messages arriving fast - queue growing
                        self._estimated_queue = 1
                    elif avg_interval > 200:
                        # Messages arriving slowly - queue draining
                        self._estimated_queue = 0
                    else:
                        # Stable
                        self._estimated_queue = max(0, self._estimated_queue - 1)

                    self._update_queue_history(self._estimated_queue)

                    self.log.debug(
                        f"Received command: {cmd} (queue~={self._estimated_queue}, interval={interval_ms:.1f}ms)")
                    self._flush_logs()

            except KeyboardInterrupt:
                self.log.info("Interrupted by user")
                self._flush_logs()
                break
            except Exception as e:
                self.log.exception(f"Error in main loop: {e}")
                self._flush_logs()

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
        self.log.info("Shutting down...")
        self._flush_logs()
        if self.socket:
            self.socket.close()
        if self.context:
            self.context.term()
        self.log.info("Done")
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
