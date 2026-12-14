"""
NDV Display Constants - Centralized configuration values.

This module contains all magic numbers, slider configurations, and default values
used across the NDV Display application.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np

# Shown in window titles / startup logs (major.minor). Keep in sync with `version` in pyproject.toml.
APP_VERSION = "3.8"


# =============================================================================
# ZMQ NETWORKING
# =============================================================================

DEFAULT_PORT = 5555
ZMQ_PORT_RETRY_COUNT = 1000
ZMQ_POLL_TIMEOUT_MS = 100


# =============================================================================
# CLIENT DEFAULTS
# =============================================================================

DEFAULT_CLIENT_WIDTH = 640
DEFAULT_CLIENT_HEIGHT = 480
DEFAULT_CLIENT_HOST = "localhost"


# =============================================================================
# RENDERING DEFAULTS
# =============================================================================

DEFAULT_BACKGROUND = np.array([0.1, 0.1, 0.1])
DEFAULT_CAMERA_DISTANCE = 6.0
DEFAULT_CAMERA_AZIMUTH = 0.0
DEFAULT_CAMERA_ELEVATION = 0.0


# =============================================================================
# SLIDER CONFIGURATION
# =============================================================================

@dataclass(frozen=True)
class SliderConfig:
    """Configuration for a slider widget with associated command.
    
    Attributes:
        name: Unique identifier for the slider (used as attribute name)
        label: Display label shown above the slider
        slider_min: Minimum slider value (integer)
        slider_max: Maximum slider value (integer)
        slider_default: Default slider value (integer)
        display_divisor: Divisor for display value (slider_value / display_divisor = displayed)
        send_divisor: Divisor for command value (slider_value / send_divisor = sent_value)
        display_format: Format string for label (e.g., "{value:.2f}x")
        command: ZMQ command name (e.g., 'SET_POINT_SIZE')
        command_param: Parameter name in command dict (e.g., 'size')
        display_suffix: Optional suffix for display (e.g., 'x', '%')
    """
    name: str
    label: str
    slider_min: int
    slider_max: int
    slider_default: int
    display_divisor: float
    send_divisor: float
    display_format: str
    command: str
    command_param: str
    display_suffix: str = ""
    log_scale: bool = False  # if True, display/send = 10**(slider_value / divisor)


# Point Cloud Sliders
POINT_SIZE_SLIDER = SliderConfig(
    name='point_size',
    label='Point Size:',
    slider_min=1,
    slider_max=300,
    slider_default=20,
    display_divisor=20.0,  # For display: value/20 = multiplier
    send_divisor=15.0,     # For rendering: value/15 = actual size
    display_format="{value:.2f}x",
    command='SET_POINT_SIZE',
    command_param='size',
)

# Field Visualization Sliders
# Field scale: log10 mapping. divisor=100 → each integer step = 0.01 dex (~2.3%).
# Range -450..+280 spans ~3.16e-5 .. ~631x; default 0 = 1.00x (double-click resets).
FIELD_SCALE_SLIDER = SliderConfig(
    name='field_scale',
    label='Field Scale:',
    slider_min=-450,
    slider_max=280,
    slider_default=0,
    display_divisor=100.0,
    send_divisor=100.0,
    display_format="{value:.4g}x",
    command='SET_FIELD_SCALE',
    command_param='size',
    log_scale=True,
)

FIELD_COLOR_SLIDER = SliderConfig(
    name='field_color',
    label='Field Color (gray):',
    slider_min=0,
    slider_max=100,
    slider_default=80,
    display_divisor=100.0,
    send_divisor=100.0,
    display_format="{value:.2f}",
    command='SET_FIELD_COLOR',
    command_param='gray',
)

FIELD_LINE_WIDTH_SLIDER = SliderConfig(
    name='field_line_width',
    label='Field Line Width:',
    slider_min=5,
    slider_max=500,
    slider_default=50,
    display_divisor=100.0,
    send_divisor=100.0,
    display_format="{value:.2f}",
    command='SET_FIELD_LINE_WIDTH',
    command_param='width',
)

# Stereo parallax scale: slider -100..+100 maps to scale -0.1..+0.1 (÷1000).
# Default -0.017 (double-click resets), applied when a 1-head dataset is loaded as stereo;
# otherwise the host sets the slider to 0 and disables it.
PARALLAX_SLIDER = SliderConfig(
    name='parallax',
    label='Parallax:',
    slider_min=-100,
    slider_max=100,
    slider_default=-17,
    display_divisor=1000.0,
    send_divisor=1000.0,
    display_format="{value:+.3f}",
    command='SET_PARALLAX',
    command_param='scale',
)

# Background RGB Sliders (all same config except name)
BACKGROUND_RED_SLIDER = SliderConfig(
    name='red',
    label='Red:',
    slider_min=0,
    slider_max=100,
    slider_default=10,  # 0.1
    display_divisor=100.0,
    send_divisor=100.0,
    display_format="{value:.2f}",
    command='SET_BACKGROUND',
    command_param='r',
)

BACKGROUND_GREEN_SLIDER = SliderConfig(
    name='green',
    label='Green:',
    slider_min=0,
    slider_max=100,
    slider_default=10,  # 0.1
    display_divisor=100.0,
    send_divisor=100.0,
    display_format="{value:.2f}",
    command='SET_BACKGROUND',
    command_param='g',
)

BACKGROUND_BLUE_SLIDER = SliderConfig(
    name='blue',
    label='Blue:',
    slider_min=0,
    slider_max=100,
    slider_default=10,  # 0.1 (slightly higher for default 0.15)
    display_divisor=100.0,
    send_divisor=100.0,
    display_format="{value:.2f}",
    command='SET_BACKGROUND',
    command_param='b',
)

# Animation Slider
FPS_SLIDER = SliderConfig(
    name='fps',
    label='Speed (FPS):',
    slider_min=1,
    slider_max=30,
    slider_default=5,
    display_divisor=1.0,
    send_divisor=1.0,
    display_format="{value:.0f} FPS",
    command='',  # FPS doesn't send a command directly
    command_param='',
)


# =============================================================================
# GROUPED SLIDER CONFIGS (for building UI sections)
# =============================================================================

POINT_CLOUD_SLIDERS = [POINT_SIZE_SLIDER]

FIELD_SLIDERS = [
    FIELD_SCALE_SLIDER,
    FIELD_COLOR_SLIDER,
    FIELD_LINE_WIDTH_SLIDER,
]

BACKGROUND_SLIDERS = [
    BACKGROUND_RED_SLIDER,
    BACKGROUND_GREEN_SLIDER,
    BACKGROUND_BLUE_SLIDER,
]


# =============================================================================
# TIMING CONSTANTS
# =============================================================================

FRAME_INDEX_THROTTLE_MS = 50
RESIZE_DEBOUNCE_MS = 200
LOG_INTERVAL_S = 2
RENDER_TIMES_CACHE_SIZE = 10


# =============================================================================
# DATA GENERATION DEFAULTS
# =============================================================================

DEFAULT_N_POINTS = 500
DEFAULT_N_DIMS = 10
DEFAULT_N_ROTATIONS = 10
DEFAULT_N_STEPS = 180
DEFAULT_N_HEADS = 4


# =============================================================================
# CHARGE PERCENTILE FILTER
# =============================================================================

# Slider position s (integer) maps to a quantile q on a smooth log-tail axis:
#   At s = -80 → q = 10**-8        (extreme low tail)
#   At s =   0 → q = 0.5           (median)
#   At s = +80 → q = 1 - 10**-8    (extreme high tail)
# Implementation: log10(q) interpolates linearly from log10(0.5) at s=0 to -8 at
# s=-80; log10(1-q) interpolates the same way from s=0 to s=+80. This avoids the
# discontinuity at the seam that a piecewise q = 10**(s/10) / q = 1 - 10**(-s/10)
# split produces, where q would jump 1.0 → 0.206 between s=0 and s=1.
# Implemented in mndv.py: NDVDisplay._charge_slider_to_quantile.
CHARGE_SLIDER_MIN = -80
CHARGE_SLIDER_MAX = 80
CHARGE_SLIDER_DIVISOR = 10.0


# =============================================================================
# DISPLAY KIND ROUTING
# =============================================================================

# Authoritative dispatch from `samples.npz :: sample_display_kind` (string)
# to the renderer class name inside the unified `display_client.py`. Adding a
# new sample kind = add an entry here + implement the renderer class. The
# schema spec lives in `external/sample_display.py` (read-only reference).
KIND_RENDERERS = {
    'text_classification':    'TextClassificationRenderer',
    'tabular_classification': 'TabularClassificationRenderer',
    'time_series_regression': 'TimeSeriesRegressionRenderer',
    # `sequence_prediction` (peaks) is structurally identical to the climate
    # time-series schema (input_series / target_true / target_pred), so it
    # reuses the same renderer rather than duplicating the panel.
    'sequence_prediction':    'TimeSeriesRegressionRenderer',
    'generic':                'GenericRenderer',
}

SAMPLE_DISPLAY_SCHEMA_VERSION = 1


# =============================================================================
# MSAA OPTIONS
# =============================================================================

MSAA_OPTIONS = ["1 (Off)", "2", "4", "8"]
MSAA_VALUES = [1, 2, 4, 8]
MSAA_DEFAULT_INDEX = 3  # x8
