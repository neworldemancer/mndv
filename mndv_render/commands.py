"""ZMQ command handlers for the render head"""

import numpy as np
import pickle
from pathlib import Path
from typing import Dict



class CommandsMixin:
    """ZMQ command handlers for the render head — mixed into mndv_cli.Open3DRenderClient (shares its state via self)."""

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
        file_path = Path(__file__).parent.parent / relative_path  # relative to repo root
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
