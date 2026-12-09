"""ZMQ host thread and WSL IP detection for MNDV Display."""

import zmq
import json
import re
import subprocess
import sys
import time
import logging
import traceback
import queue as _queue

from PyQt6.QtCore import QThread, pyqtSignal

from mndv_constants import DEFAULT_PORT

log = logging.getLogger("host")


def get_wsl_host_ip():
    """Parse ipconfig to find the WSL adapter IPv4 address (Windows only).

    Raises RuntimeError when not on Windows or no WSL adapter exists
    (e.g. WSL mirrored networking, where localhost works).
    """
    if sys.platform != 'win32':
        raise RuntimeError("WSL host IP only exists on Windows")
    try:
        result = subprocess.run(['ipconfig'], capture_output=True, text=True)
    except OSError as e:
        raise RuntimeError(f"ipconfig failed: {e}") from e

    lines = result.stdout.split('\n')
    in_wsl_section = False

    for line in lines:
        # Look for WSL adapter section
        if 'WSL' in line and 'adapter' in line.lower():
            in_wsl_section = True
            continue

        # Look for IPv4 in WSL section
        if in_wsl_section and 'IPv4' in line:  # 'IPv4 Address' / localized variants
            # Extract IP: "   IPv4 Address. . . . . . . . . . . : 172.19.208.1"
            match = re.search(r':\s*(\d+\.\d+\.\d+\.\d+)', line)
            if match:
                return match.group(1)

    raise RuntimeError("Could not find WSL adapter IP in ipconfig output")


def to_wsl_path(win_path) -> str:
    """Translate a Windows path to its WSL path via `wslpath` (falls back to /mnt/<drive>/...)."""
    p = str(win_path).replace('\\', '/')
    try:
        out = subprocess.run(['wsl', '-e', 'wslpath', '-a', p],
                             capture_output=True, text=True, timeout=30, check=True).stdout.strip()
        if out:
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    drive, rest = p.split(':', 1)
    return f"/mnt/{drive.lower()}{rest}"


class ZMQHostThread(QThread):
    """Thread for ZMQ ROUTER server."""

    client_registered = pyqtSignal(str, int, int)  # client_id, width, height
    image_received = pyqtSignal(object, bytes, tuple, float)  # client_id, data, shape, render_ms
    response_received = pyqtSignal(object, dict)  # client_id, response
    port_bound = pyqtSignal(int)  # Emits actual port after successful bind

    def __init__(self, port=DEFAULT_PORT, config=None):
        super().__init__()
        self.port = port
        self.ip = '127.0.0.1'
        self.config = config or {}

        # Config values with defaults
        zmq_config = self.config.get('zmq', {})
        self.poll_timeout_ms = zmq_config.get('poll_timeout_ms', 100)
        self.port_retry_count = zmq_config.get('port_retry_count', 1000)

        try:
            self.ip = get_wsl_host_ip()
        except RuntimeError:
            pass

        self.running = False
        self.cleaning_up = False
        self.context = None
        self.socket = None
        self.clients = {}  # identity -> client_id  (only touched inside run())
        self._id_to_identity = {}  # client_id -> identity  (O(1) reverse lookup)
        self.pending_commands = {}  # client_id -> list of commands  (only touched inside run())

        # Thread-safe outgoing queue: main thread enqueues, run() drains and sends
        self._outgoing: _queue.Queue = _queue.Queue()
        # Read-only snapshot for main thread (int assignment is GIL-atomic)
        self._client_count = 0

        # Queue monitoring
        self.in_flight = {}  # client_id -> count of sent commands awaiting response
        self.total_sent = 0
        self.total_received = 0
        self._last_log_time = 0

    def run(self):
        """Run ZMQ server loop."""
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.ROUTER)

        self.socket.setsockopt(zmq.SNDHWM, 0)  # No send high-water mark
        self.socket.setsockopt(zmq.RCVHWM, 0)  # No recv high-water mark

        # Try binding, incrementing port if in use
        # Bind to all interfaces so both WSL clients and local display clients can connect
        for attempt in range(self.port_retry_count):
            try:
                # self.socket.bind(f"tcp://0.0.0.0:{self.port}")
                self.socket.bind(f"tcp://*:{self.port}")
                break
            except zmq.ZMQError as e:
                if e.errno == zmq.EADDRINUSE and attempt < self.port_retry_count - 1:
                    self.port += 1
                else:
                    raise

        self.port_bound.emit(self.port)
        log.info(f" ZMQ ROUTER listening on port {self.port}")

        self.running = True
        while self.running:
            self._drain_outgoing()
            try:
                if self.socket.poll(self.poll_timeout_ms):
                    # ROUTER receives: [identity, empty, message]
                    frames = self.socket.recv_multipart()

                    if len(frames) >= 2:
                        identity = frames[0]
                        message = frames[-1]

                        try:
                            data = message.decode('utf-8')
                            msg = json.loads(data)
                            self._handle_message(identity, msg)
                        except Exception as e:
                            msg_no_im = {k:(v if k != 'image_bytes' else '---') for k, v in msg.items() }
                            log.error(f" Parse error: {e}, identity: {identity}, message: {msg_no_im}")
                            tb = traceback.format_exc()
                            log.error(f" Traceback: \n {tb}\n")

            except Exception as e:
                if self.running:
                    log.info(f" Error: {e}")

        self._cleanup()

    def _handle_message(self, identity, msg):
        """Handle message from client."""
        client_id = msg.get('client_id', -1)
        msg_type = msg.get('type', '')
        if 'image_bytes' not in msg:
            log.debug(f"Received message from client={identity}, msg={msg}")

        # Handle display client registration (string IDs like "display:image")
        if msg_type == 'REGISTER_DISP':
            self.clients[identity] = client_id
            self._id_to_identity[client_id] = identity
            self.in_flight[client_id] = 0  # Initialize in-flight counter for display clients
            self._client_count = len(self.clients)
            log.info(f" Display client '{client_id}' registered")
            self.client_registered.emit(client_id, 0, 0)

            # Send any pending commands (e.g., load_samples sent before client connected)
            if client_id in self.pending_commands:
                for cmd in self.pending_commands[client_id]:
                    self._send_to_client(identity, cmd)
                del self.pending_commands[client_id]
        elif msg_type == 'REGISTER':
            self.clients[identity] = client_id
            self._id_to_identity[client_id] = identity
            self.in_flight[client_id] = 0  # Initialize in-flight counter
            self._client_count = len(self.clients)
            width = msg.get('width', 800)
            height = msg.get('height', 600)
            log.info(f" Client {client_id} registered (identity={identity})")
            self.client_registered.emit(str(client_id), width, height)

            # Send any pending commands
            if client_id in self.pending_commands:
                for cmd in self.pending_commands[client_id]:
                    self._send_to_client(identity, cmd)
                del self.pending_commands[client_id]

        elif 'ok' in msg:
            # Response from client - decrement in-flight counter
            self.total_received += 1
            if client_id in self.in_flight and self.in_flight[client_id] > 0:
                self.in_flight[client_id] -= 1

            # Log queue stats periodically (every 1 second)
            now = time.perf_counter()
            if now - self._last_log_time >= 1.0:
                self._log_queue_stats()
                self._last_log_time = now

            if 'image_bytes' in msg:
                # Image data
                img_bytes = bytes.fromhex(msg['image_bytes'])
                shape = tuple(msg['shape'])
                render_ms = msg.get('render_ms', 0)
                self.image_received.emit(client_id, img_bytes, shape, render_ms)
            else:
                self.response_received.emit(client_id, msg)

    def _send_to_client(self, identity, cmd):
        """Send command to specific client."""
        self.socket.send_multipart([identity, json.dumps(cmd).encode()])

        # Track in-flight commands (only for numeric render clients)
        self.total_sent += 1
        client_id = self.clients.get(identity, -1)
        if isinstance(client_id, int) and client_id >= 0:
            self.in_flight[client_id] = self.in_flight.get(client_id, 0) + 1

    def _log_queue_stats(self):
        """Log queue statistics."""
        total_in_flight = sum(self.in_flight.values())
        in_flight_int = {cid: cnt for cid, cnt in self.in_flight.items() if isinstance(cid, int)}
        in_flight_rest = {cid: cnt for cid, cnt in self.in_flight.items() if not isinstance(cid, int)}
        in_flight_merged = sorted(in_flight_int.items())+list(in_flight_rest.items())
        per_client = ", ".join(f"c{cid}:{cnt}" for cid, cnt in in_flight_merged)

        log.debug(f" sent={self.total_sent} recv={self.total_received} in_flight={total_in_flight} ({per_client})")

    # ------------------------------------------------------------------
    # Public interface — safe to call from any thread; only enqueues.
    # All actual socket work happens inside run() via _drain_outgoing().
    # ------------------------------------------------------------------

    def send_command(self, client_id, cmd):
        """Queue a command for a specific client (thread-safe)."""
        self._outgoing.put(('send', client_id, cmd))

    def send_to_all(self, cmd, type_filter=None):
        """Queue a broadcast command (thread-safe).

        type_filter: only send to clients whose identity contains this string.
        """
        self._outgoing.put(('broadcast', type_filter, cmd))

    def remove_client(self, client_id):
        """Queue removal of a client from tracking (thread-safe)."""
        self._outgoing.put(('remove', client_id))

    def stop(self):
        """Queue server stop — sends QUIT to render clients then shuts down (thread-safe)."""
        self._outgoing.put(('stop',))

    # ------------------------------------------------------------------
    # Internal — only called from inside run()
    # ------------------------------------------------------------------

    def _drain_outgoing(self):
        """Process all pending outgoing items from the queue (runs in ZMQ thread)."""
        try:
            while True:
                item = self._outgoing.get_nowait()
                action = item[0]

                if action == 'send':
                    client_id, cmd = item[1], item[2]
                    identity = self._id_to_identity.get(client_id)
                    if identity:
                        self._send_to_client(identity, cmd)
                    else:
                        self.pending_commands.setdefault(client_id, []).append(cmd)

                elif action == 'broadcast':
                    type_filter, cmd = item[1], item[2]
                    for identity in list(self.clients):
                        if type_filter is None or type_filter in identity.decode():
                            self._send_to_client(identity, cmd)

                elif action == 'remove':
                    client_id = item[1]
                    identity_to_remove = self._id_to_identity.pop(client_id, None)
                    if identity_to_remove:
                        del self.clients[identity_to_remove]
                        log.info(f" Removed client {client_id} from ZMQ tracking")
                    self.pending_commands.pop(client_id, None)
                    self.in_flight.pop(client_id, None)
                    self._client_count = len(self.clients)
                    if self.cleaning_up and len(self.clients) == 0:
                        self.running = False

                elif action == 'stop':
                    # Send QUIT to render clients only; display clients quit via _kill_display_clients
                    for identity in list(self.clients):
                        if 'head_renderer' in identity.decode():
                            self._send_to_client(identity, {'cmd': 'QUIT'})
                    self.cleaning_up = True
                    if len(self.clients) == 0:
                        self.running = False

        except _queue.Empty:
            pass
        except Exception as e:
            log.error(f" Error processing outgoing queue item: {e}")
            log.error(f" Traceback:\n{traceback.format_exc()}")
            # Thread continues — next iteration will drain remaining items

    def _cleanup(self):
        """Cleanup ZMQ."""
        if self.socket:
            self.socket.close()

        time.sleep(0.5)
        if self.context:
            self.context.term()
        log.info(" ZMQ cleaned up")
