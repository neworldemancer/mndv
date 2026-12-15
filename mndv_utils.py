"""
NDV Display Utilities - Reusable components for the Qt host.

This module provides:
- ThrottledSender: Rate-limited command sending with coalescing
- AutoFPSController: Manages auto-FPS animation state
"""

from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QTimer


class ThrottledSender:
    """Rate-limited sender that coalesces rapid requests.
    
    When requests come faster than the throttle interval, only the most
    recent value is sent after the interval elapses.
    
    Example usage:
        sender = ThrottledSender(
            send_fn=lambda idx: broadcast({'cmd': 'SET_FRAME_INDEX', 'index': idx}),
            throttle_ms=50
        )
        sender.request(10)  # Sends immediately
        sender.request(11)  # Coalesced - waits for timer
        sender.request(12)  # Coalesced - replaces 11
        # After 50ms, sends 12
    """
    
    def __init__(
        self,
        send_fn: Callable[[Any], None],
        throttle_ms: int = 50,
    ):
        """Initialize throttled sender.
        
        Args:
            send_fn: Function to call with the value when sending
            throttle_ms: Minimum interval between sends in milliseconds
        """
        self._send_fn = send_fn
        self._throttle_ms = throttle_ms
        
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._on_timer)
        
        self._pending = False
        self._pending_value: Any = None
        self._last_sent_value: Any = None
        
    def request(self, value: Any):
        """Request to send a value (throttled).
        
        Args:
            value: Value to send
        """
        self._pending_value = value
        if not self._pending:
            # No pending send - send immediately
            self._do_send()
            
    def _do_send(self):
        """Actually send the pending value."""
        self._send_fn(self._pending_value)
        self._last_sent_value = self._pending_value
        # Mark pending and start timer
        self._pending = True
        self._timer.start(self._throttle_ms)
        
    def _on_timer(self):
        """Timer callback - send if value changed."""
        self._pending = False
        if self._pending_value != self._last_sent_value:
            self._do_send()
            
    def stop(self):
        """Stop the timer and clear state."""
        self._timer.stop()
        self._pending = False
        
    @property
    def last_sent(self) -> Any:
        """Get the last value that was actually sent."""
        return self._last_sent_value


class AutoFPSController:
    """Manages auto-FPS animation mode state.
    
    In auto-FPS mode, the next frame is triggered immediately when all
    clients have completed rendering the current frame. This achieves
    maximum throughput instead of fixed FPS timing.
    
    Usage:
        controller = AutoFPSController(
            client_count=4,
            on_all_received=advance_frame,
            on_display_images=update_viewports
        )
        # When enabled and a render completes:
        controller.on_image_received(client_id, image_data)
    """
    
    def __init__(
        self,
        client_count: int,
        on_all_received: Callable[[], None],
        on_display_images: Callable[[dict[int, Any]], None],
    ):
        """Initialize controller.
        
        Args:
            client_count: Number of clients to wait for
            on_all_received: Called when all clients have rendered
            on_display_images: Called with client_id -> image_data dict to display
        """
        self._client_count = client_count
        self._on_all_received = on_all_received
        self._on_display_images = on_display_images
        
        self._enabled = False
        self._pending: set[int] = set()
        self._images: dict[int, Any] = {}
        
    @property
    def enabled(self) -> bool:
        """Whether auto-FPS mode is enabled."""
        return self._enabled
        
    @enabled.setter
    def enabled(self, value: bool):
        """Enable or disable auto-FPS mode."""
        if value and not self._enabled:
            # Enabling - reset state and prepare for first frame
            self._pending = set(range(self._client_count))
            self._images.clear()
        elif not value and self._enabled:
            # Disabling - flush any buffered images
            self.flush()
        self._enabled = value
        
    def set_client_count(self, count: int):
        """Update the number of clients to wait for."""
        self._client_count = count
        if self._enabled:
            # Reset pending set with new count
            self._pending = set(range(count))
            
    def on_image_received(self, client_id: int, image_data: Any) -> bool:
        """Handle an image received from a client.
        
        Args:
            client_id: ID of the client that rendered
            image_data: Tuple of (image_bytes, shape, render_ms) or similar
            
        Returns:
            True if this was processed in auto-FPS mode, False otherwise
        """
        if not self._enabled:
            return False
            
        # Buffer the image
        self._images[client_id] = image_data
        self._pending.discard(client_id)
        
        # Check if all clients have rendered
        if not self._pending:
            # All received - display and advance
            self._on_display_images(self._images)
            self._images.clear()
            self._pending = set(range(self._client_count))
            self._on_all_received()
            
        return True
        
    def flush(self):
        """Display any buffered images and clear state."""
        if self._images:
            self._on_display_images(self._images)
        self._images.clear()
        self._pending.clear()
        
    def reset(self):
        """Reset state for new frame sequence."""
        self._pending = set(range(self._client_count))
        self._images.clear()
