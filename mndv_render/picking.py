"""Screen-space point picking"""

import numpy as np
import open3d as o3d



class PickingMixin:
    """Screen-space point picking — mixed into mndv_cli.Open3DRenderClient (shares its state via self)."""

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
