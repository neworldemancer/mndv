"""
NDV Display Client Utilities - Support classes for render client.

This module provides:
- CommandDispatcher: Dispatch pattern for handling ZMQ commands
- DirtyFlagsManager: Centralized dirty flag management with dependencies
- Frame: Dataclass for normalized frame format
- FrameManager: Manages frame loading and access
"""

from dataclasses import dataclass
from typing import Optional, Callable, Dict, Any, List
import numpy as np
import os
import pickle
import logging
import sys
from pathlib import Path


def hard_exit(code: int = 0):
    """Exit now, skipping interpreter teardown.

    Open3D's OffscreenRenderer destructor can crash at teardown, and on Windows Open3D 0.20 turns
    `os._exit(0)` into exit code 127 — TerminateProcess keeps the real code.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    logging.shutdown()
    if sys.platform == 'win32':
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.TerminateProcess(ctypes.c_void_p(k.GetCurrentProcess()), code)
    os._exit(code)


@dataclass
class Frame:
    """Normalized frame data structure.
    
    Attributes:
        xyz: Nx3 array of point positions
        colors: Dict of color_mode -> Nx3 RGB colors, or single Nx3 array
        field: Optional Nx3 array of field/normal vectors
    """
    xyz: np.ndarray
    colors: Any  # Dict[str, np.ndarray] or np.ndarray
    field: Optional[np.ndarray] = None
    
    @classmethod
    def from_tuple(cls, frame_tuple: tuple) -> 'Frame':
        """Create Frame from legacy tuple format.
        
        Supports:
            (xyz, colors) - 2-tuple
            (xyz, colors, field) - 3-tuple
        """
        if len(frame_tuple) == 2:
            xyz, colors = frame_tuple
            return cls(xyz=xyz, colors=colors, field=None)
        else:
            xyz, colors, field_data = frame_tuple
            return cls(xyz=xyz, colors=colors, field=field_data)


class FrameManager:
    """Manages frame loading and access.
    
    Normalizes various frame formats and provides unified access.
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.log = logger or logging.getLogger(__name__)
        self._frames: List[Frame] = []
        self._current_idx: int = 0
        
    def load_from_file(self, file_path: Path) -> int:
        """Load frames from pickle file.
        
        Args:
            file_path: Path to pickle file with frame data
            
        Returns:
            Number of frames loaded
            
        Raises:
            Exception if file cannot be loaded
        """
        self.log.info(f"Loading frames from: {file_path}")
        with open(file_path, 'rb') as f:
            raw_frames = pickle.load(f)
            
        self._frames = [Frame.from_tuple(f) for f in raw_frames]
        self._current_idx = 0
        self.log.info(f"Loaded {len(self._frames)} frames")
        return len(self._frames)
    
    def set_index(self, idx: int) -> bool:
        """Set current frame index.
        
        Args:
            idx: Frame index to select
            
        Returns:
            True if index changed, False if same or invalid
        """
        if 0 <= idx < len(self._frames):
            if idx != self._current_idx:
                self._current_idx = idx
                return True
        return False
    
    @property
    def current_frame(self) -> Optional[Frame]:
        """Get current frame, or None if no frames loaded."""
        if self._frames and 0 <= self._current_idx < len(self._frames):
            return self._frames[self._current_idx]
        return None
    
    @property
    def current_index(self) -> int:
        """Get current frame index."""
        return self._current_idx
    
    @property
    def frame_count(self) -> int:
        """Get total number of frames."""
        return len(self._frames)
    
    def __len__(self) -> int:
        return len(self._frames)
    
    def __bool__(self) -> bool:
        return len(self._frames) > 0


class DirtyFlagsManager:
    """Manages dirty flags with automatic dependency propagation.
    
    When a flag is set dirty, dependent flags are also marked dirty.
    For example, changing the frame should also mark the field as dirty.
    """
    
    def __init__(self):
        self._flags: Dict[str, bool] = {}
        self._dependencies: Dict[str, List[str]] = {}
        
    def register(self, name: str, depends_on: Optional[List[str]] = None):
        """Register a new dirty flag.
        
        Args:
            name: Flag name
            depends_on: List of flags that should trigger this flag when set
        """
        self._flags[name] = False
        # Store reverse dependencies: when X is set, also set Y
        if depends_on:
            for dep in depends_on:
                if dep not in self._dependencies:
                    self._dependencies[dep] = []
                self._dependencies[dep].append(name)
                
    def set_dirty(self, name: str):
        """Mark a flag as dirty, propagating to dependents."""
        self._flags[name] = True
        # Propagate to dependent flags
        for dependent in self._dependencies.get(name, []):
            self._flags[dependent] = True
            
    def is_dirty(self, name: str) -> bool:
        """Check if flag is dirty."""
        return self._flags.get(name, False)
    
    def clear(self, name: str):
        """Clear a dirty flag."""
        self._flags[name] = False
        
    def clear_all(self):
        """Clear all dirty flags."""
        for name in self._flags:
            self._flags[name] = False
            
    def get_dirty_flags(self) -> List[str]:
        """Get list of all dirty flag names."""
        return [name for name, dirty in self._flags.items() if dirty]


class CommandDispatcher:
    """Dispatches commands to registered handlers.
    
    Replaces long if/elif chains with a dictionary-based dispatch pattern.
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.log = logger or logging.getLogger(__name__)
        self._handlers: Dict[str, Callable[[Dict], Dict]] = {}
        
    def register(self, command: str, handler: Callable[[Dict], Dict]):
        """Register a handler for a command.
        
        Args:
            command: Command name (case-insensitive, stored uppercase)
            handler: Function taking request dict, returning response dict
        """
        self._handlers[command.upper()] = handler
        
    def dispatch(self, request: Dict[str, Any], client_id: Any = None) -> Dict[str, Any]:
        """Dispatch a command to its handler.
        
        Args:
            request: Request dict with 'cmd' key
            client_id: Optional client ID to include in response
            
        Returns:
            Response dict with 'ok' key and optional error/data
        """
        cmd = request.get('cmd', '').upper()
        response = {'ok': False}
        if client_id is not None:
            response['client_id'] = client_id
            
        handler = self._handlers.get(cmd)
        if handler:
            try:
                result = handler(request)
                response.update(result)
            except Exception as e:
                self.log.exception(f"Handler error for {cmd}: {e}")
                response['error'] = str(e)
        else:
            response['error'] = f'Unknown command: {cmd}'
            
        return response
    
    @property
    def commands(self) -> List[str]:
        """Get list of registered commands."""
        return list(self._handlers.keys())
