"""
NDV Display Widgets - Reusable UI components and builders.

This module provides:
- SliderWidget: Factory-created slider with label and value display
- ControlPanelBuilder: Builds the main control panel UI
"""

from dataclasses import dataclass
from typing import Callable, Optional, Dict, Any, List
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider,
    QGroupBox, QCheckBox, QComboBox, QPushButton, QLineEdit,
    QTabWidget, QSizePolicy, QFormLayout, QFrame
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QIntValidator

from mndv_constants import SliderConfig


class DoubleClickResetSlider(QSlider):
    """QSlider that resets to a stored default value on double-click."""

    def __init__(self, orientation, default_value: int, parent: Optional[QWidget] = None):
        super().__init__(orientation, parent)
        self._default_value = default_value

    def mouseDoubleClickEvent(self, event):
        # Reset to default — fires valueChanged so listeners stay in sync
        self.setValue(self._default_value)
        event.accept()


class SliderWidget(QWidget):
    """A slider widget with label and value display.

    Created from a SliderConfig, handles value formatting and change callbacks.
    Supports linear or log10 mapping (via SliderConfig.log_scale): when log_scale
    is True, displayed/sent value = 10**(slider_value / divisor).

    Signals:
        value_changed(float): Emitted when slider value changes (after mapping applied)
    """

    value_changed = pyqtSignal(float)

    def __init__(self, config: SliderConfig, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.config = config
        self._setup_ui()

    def _decode(self, slider_value: int, divisor: float) -> float:
        """Map raw integer slider value to a real-valued display/send number."""
        raw = slider_value / divisor
        if getattr(self.config, 'log_scale', False):
            return 10.0 ** raw
        return raw

    def _setup_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.setLayout(layout)

        # Label
        layout.addWidget(QLabel(self.config.label))

        # Slider — double-click resets to default
        self.slider = DoubleClickResetSlider(
            Qt.Orientation.Horizontal, self.config.slider_default
        )
        self.slider.setRange(self.config.slider_min, self.config.slider_max)
        self.slider.setValue(self.config.slider_default)
        self.slider.valueChanged.connect(self._on_value_changed)
        layout.addWidget(self.slider)

        # Value display label
        initial_display = self._decode(self.config.slider_default, self.config.display_divisor)
        self.value_label = QLabel(self._format_display(initial_display))
        layout.addWidget(self.value_label)

    def _format_display(self, value: float) -> str:
        """Format value for display using config format string."""
        return self.config.display_format.format(value=value)

    def _on_value_changed(self, slider_value: int):
        """Handle slider value change."""
        display_value = self._decode(slider_value, self.config.display_divisor)
        send_value = self._decode(slider_value, self.config.send_divisor)

        self.value_label.setText(self._format_display(display_value))
        self.value_changed.emit(send_value)

    def value(self) -> int:
        """Get current slider value (raw integer)."""
        return self.slider.value()

    def setValue(self, value: int):
        """Set slider value (raw integer)."""
        self.slider.setValue(value)

    def setEnabled(self, enabled: bool):
        """Enable or disable the slider."""
        self.slider.setEnabled(enabled)
        self.value_label.setEnabled(enabled)

    def get_send_value(self) -> float:
        """Get current value ready for sending (after mapping applied)."""
        return self._decode(self.slider.value(), self.config.send_divisor)


def create_slider_group(
    sliders: List[SliderConfig],
    callback: Callable[[str, float], None],
    group_title: Optional[str] = None,
) -> tuple[QWidget, Dict[str, SliderWidget]]:
    """Create a group of sliders with a common callback.
    
    Args:
        sliders: List of SliderConfig objects
        callback: Function called with (slider_name, send_value) on change
        group_title: Optional title for groupbox wrapper
        
    Returns:
        (widget, slider_dict) where slider_dict maps name -> SliderWidget
    """
    container = QGroupBox(group_title) if group_title else QWidget()
    layout = QVBoxLayout()
    container.setLayout(layout)
    
    slider_widgets = {}
    
    for config in sliders:
        slider = SliderWidget(config)
        slider.value_changed.connect(lambda v, name=config.name: callback(name, v))
        layout.addWidget(slider)
        slider_widgets[config.name] = slider
        
    return container, slider_widgets


class GenericSliderHandler:
    """Handles slider changes and broadcasts commands to clients.
    
    Centralizes the pattern of:
    1. Update label with display value
    2. Send command with send value
    3. Trigger render
    """
    
    def __init__(
        self,
        broadcast_fn: Callable[[Dict[str, Any]], None],
        render_fn: Callable[[], None],
    ):
        """Initialize handler.
        
        Args:
            broadcast_fn: Function to broadcast command dict to clients
            render_fn: Function to trigger re-render
        """
        self._broadcast = broadcast_fn
        self._render = render_fn
        self._sliders: Dict[str, SliderWidget] = {}
        
    def register_slider(self, slider: SliderWidget):
        """Register a slider widget for handling."""
        config = slider.config
        self._sliders[config.name] = slider
        
        # Connect with closure to capture config
        def make_handler(cfg: SliderConfig):
            def handler(send_value: float):
                if cfg.command:  # Some sliders don't send commands (e.g., FPS)
                    self._broadcast({
                        'cmd': cfg.command,
                        cfg.command_param: send_value
                    })
                    self._render()
            return handler
            
        slider.value_changed.connect(make_handler(config))
        
    def get_slider(self, name: str) -> Optional[SliderWidget]:
        """Get a registered slider by name."""
        return self._sliders.get(name)
    
    def get_all_values(self) -> Dict[str, float]:
        """Get all slider send values as a dict."""
        return {name: s.get_send_value() for name, s in self._sliders.items()}
