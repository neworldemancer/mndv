"""
ZeroMQ Client Renderer for Open3D OffscreenRenderer.

Connects to Qt host on port 5555 and waits for rendering commands.
Each instance has an ID used for routing.

Usage (in WSL):
    pushd /mnt/d/development/Transformer_MSU_scripts
    uv run python vis_v3.6.test_cli_zmq.py --id 0
    popd

v3.6.test_cli_zmq - Client mode (connects to Qt host)
"""

import json
import time
import argparse
import logging
import numpy as np
import open3d as o3d
import zmq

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

        self._initialize_renderer()

    def _initialize_renderer(self):
        """Initialize Open3D OffscreenRenderer."""
        self.log.info(f"Creating OffscreenRenderer {self.width}x{self.height}...")

        try:
            if self.renderer is not None:
                del self.renderer
                self.log.info("Deleted old renderer")
                self.renderer = None
                self.scene = None

            self.renderer = o3d.visualization.rendering.OffscreenRenderer(
                self.width, self.height
            )
            self.log.info("OffscreenRenderer created")

            self.scene = self.renderer.scene
            self.scene.set_background(self.background_color)
            self.log.info("Scene created with background color ")

            self.material = o3d.visualization.rendering.MaterialRecord()
            self.log.info("MaterialRecord created")
            self.material.shader = "defaultUnlit"
            self.material.point_size = self.point_size

            self.log.info("Renderer initialized successfully")
            return True

        except Exception as e:
            self.log.exception(f"FAIL: {e}")
            return False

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
        """Resize renderer."""
        if width == self.width and height == self.height:
            return True

        self.log.info(f"Resize: {self.width}x{self.height} -> {width}x{height}")
        self.width = width
        self.height = height

        old_cloud = self.cloud
        self._initialize_renderer()

        if old_cloud is not None:
            self.cloud = old_cloud
            self.scene.add_geometry("cloud", self.cloud, self.material)
            self._update_camera()

        return True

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

    def set_camera(self, distance=None, azimuth=None, elevation=None):
        """Set camera parameters."""
        if distance is not None:
            self.camera_distance = float(distance)
        if azimuth is not None:
            self.camera_azimuth = float(azimuth)
        if elevation is not None:
            self.camera_elevation = float(np.clip(elevation, -89, 89))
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

    def render(self):
        """Render and return image as numpy array."""
        if self.renderer is None:
            return None

        t0 = time.perf_counter()
        img = self.renderer.render_to_image()
        t1 = time.perf_counter()

        img_array = np.asarray(img)
        render_ms = (t1 - t0) * 1000
        print(f"[CLIENT-{self.client_id}] Rendered {img_array.shape} in {render_ms:.1f}ms")

        return img_array, render_ms

    def _send(self, msg_dict):
        """Send message with client_id."""
        msg_dict['client_id'] = self.client_id
        self.socket.send_json(msg_dict)

    def _handle_command(self, request):
        """Handle a command from host."""
        cmd = request.get('cmd', '').upper()
        response = {'ok': False, 'client_id': self.client_id}

        if cmd == 'SET_POINTS':
            xyz = np.array(request.get('xyz', [])).reshape(-1, 3)
            colors = request.get('colors')
            if colors is not None:
                colors = np.array(colors).reshape(-1, 3)
            response['ok'] = self.set_points(xyz, colors)

        elif cmd == 'SET_ALL_FRAMES':
            # Receive all frames at once
            print("receiving frames...")
            frames_data = request.get('frames', [])
            print("receiving (len(frames_data))=", len(frames_data))

            self.frames = []
            for frame in frames_data:
                xyz = np.array(frame['xyz']).reshape(-1, 3)
                colors = np.array(frame['colors']).reshape(-1, 3) if frame.get('colors') else None
                self.frames.append((xyz, colors))
            self.current_frame_idx = 0
            if self.frames:
                xyz, colors = self.frames[0]
                self.set_points(xyz, colors)
            print(f"[CLIENT-{self.client_id}] Loaded {len(self.frames)} frames")
            response['ok'] = True
            response['num_frames'] = len(self.frames)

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
            response['ok'] = self.resize(
                request.get('width', self.width),
                request.get('height', self.height)
            )

        elif cmd == 'RENDER':
            result = self.render()
            if result is not None:
                img, render_ms = result
                response['ok'] = True
                response['shape'] = list(img.shape)
                response['dtype'] = str(img.dtype)
                response['render_ms'] = render_ms
                response['image_bytes'] = img.tobytes().hex()  # Hex encode for JSON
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
        print(f"[CLIENT-{self.client_id}] Connecting to {server_addr}...")

        self.socket.connect(server_addr)

        # Register with host
        self._send({
            'type': 'REGISTER',
            'width': self.width,
            'height': self.height
        })

        print(f"[CLIENT-{self.client_id}] Connected and registered")

        # Main loop
        running = True
        while running:
            try:
                # Wait for command from host
                if self.socket.poll(1000):  # 1s timeout
                    message = self.socket.recv_json()
                    response = self._handle_command(message)
                    self._send(response)

                    if response.get('quit'):
                        running = False

            except KeyboardInterrupt:
                print(f"\n[CLIENT-{self.client_id}] Interrupted")
                break
            except Exception as e:
                print(f"[CLIENT-{self.client_id}] Error: {e}")
                import traceback
                traceback.print_exc()

        self.shutdown()

    def shutdown(self):
        """Clean shutdown."""
        print(f"[CLIENT-{self.client_id}] Shutting down...")
        if self.socket:
            self.socket.close()
        if self.context:
            self.context.term()
        print(f"[CLIENT-{self.client_id}] Done")


def setup_logger(client_id):
    """Setup file logger for this client."""
    log_file = f"log_cl_{client_id}.log"

    # Create logger
    logger = logging.getLogger(f"client_{client_id}")
    logger.setLevel(logging.DEBUG)

    # File handler
    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.DEBUG)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)

    # Format
    formatter = logging.Formatter('%(asctime)s [CLIENT-%(name)s] %(message)s',
                                  datefmt='%H:%M:%S')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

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
