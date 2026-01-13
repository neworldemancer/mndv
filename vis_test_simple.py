"""Simple Open3D visualization with key callbacks for interactive drawing."""

import numpy as np
import open3d as o3d
import time


class SimpleVisualizer:
    """Simple Open3D visualizer with keyboard callbacks."""

    def __init__(self):
        self.vis = None
        self.point_cloud = None
        self.mesh = None
        self.coordinate_frame = None
        self.current_mode = "points"
        self.animation_running = False
        self.point_size = 3.0

    def create_initial_geometry(self):
        """Create initial point cloud and mesh geometries."""
        print("Creating initial geometries...")

        # Create point cloud (sphere)
        n_points = 2000
        phi = np.random.uniform(0, 2*np.pi, n_points)
        costheta = np.random.uniform(-1, 1, n_points)
        theta = np.arccos(costheta)
        r = np.random.uniform(0.8, 1.2, n_points)

        x = r * np.sin(theta) * np.cos(phi)
        y = r * np.sin(theta) * np.sin(phi)
        z = r * np.cos(theta)

        points = np.column_stack([x, y, z])
        colors = np.abs(points)  # Use absolute coordinates as colors
        colors = colors / np.max(colors)  # Normalize to [0,1]

        self.point_cloud = o3d.geometry.PointCloud()
        self.point_cloud.points = o3d.utility.Vector3dVector(points)
        self.point_cloud.colors = o3d.utility.Vector3dVector(colors)

        # Create mesh (cube)
        self.mesh = o3d.geometry.TriangleMesh.create_box(width=1.0, height=1.0, depth=1.0)
        self.mesh.translate([-0.5, -0.5, -0.5])  # Center at origin
        self.mesh.paint_uniform_color([0.7, 0.3, 0.3])  # Red color
        self.mesh.compute_vertex_normals()

        # Create coordinate frame
        self.coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.5)

        print(f"✓ Created point cloud with {len(self.point_cloud.points)} points")
        print("✓ Created mesh and coordinate frame")

    def setup_visualizer(self):
        """Setup the visualizer with render options."""
        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window("Simple Open3D Visualizer - Press H for help", width=1000, height=800)

        # Set render options
        render_option = self.vis.get_render_option()
        render_option.background_color = np.array([0.05, 0.05, 0.1])  # Dark blue
        render_option.point_size = self.point_size
        render_option.line_width = 2.0
        render_option.show_coordinate_frame = True

        # Add initial geometry
        self.vis.add_geometry(self.point_cloud)
        self.vis.add_geometry(self.coordinate_frame)

        print("✓ Visualizer setup complete")

    def register_key_callbacks(self):
        """Register keyboard callbacks."""
        # Help
        self.vis.register_key_callback(ord('H'), self.key_help)

        # Geometry switching
        self.vis.register_key_callback(ord('1'), self.key_show_points)
        self.vis.register_key_callback(ord('2'), self.key_show_mesh)
        self.vis.register_key_callback(ord('3'), self.key_show_both)

        # Point cloud operations
        self.vis.register_key_callback(ord('R'), self.key_regenerate_points)
        self.vis.register_key_callback(ord('C'), self.key_change_colors)

        # Point size controls
        self.vis.register_key_callback(ord('='), self.key_increase_point_size)  # + key
        self.vis.register_key_callback(ord('-'), self.key_decrease_point_size)

        # Animation
        self.vis.register_key_callback(ord('A'), self.key_toggle_animation)

        # Reset view
        self.vis.register_key_callback(ord('V'), self.key_reset_view)

        # Background color
        self.vis.register_key_callback(ord('B'), self.key_change_background)

        # Save screenshot
        self.vis.register_key_callback(ord('S'), self.key_save_screenshot)

        # Exit
        self.vis.register_key_callback(ord('Q'), self.key_quit)

        print("✓ Key callbacks registered")

    def key_help(self, vis):
        """Show help information."""
        print("\n" + "="*60)
        print("KEYBOARD CONTROLS:")
        print("="*60)
        print("H - Show this help")
        print("1 - Show point cloud only")
        print("2 - Show mesh only")
        print("3 - Show both point cloud and mesh")
        print("R - Regenerate point cloud")
        print("C - Change point cloud colors")
        print("+ - Increase point size")
        print("- - Decrease point size")
        print("A - Toggle animation")
        print("V - Reset camera view")
        print("B - Change background color")
        print("S - Save screenshot")
        print("Q - Quit application")
        print("="*60)
        return False

    def key_show_points(self, vis):
        """Show only point cloud."""
        print("Switching to point cloud view...")
        vis.clear_geometries()
        vis.add_geometry(self.point_cloud)
        vis.add_geometry(self.coordinate_frame)
        self.current_mode = "points"
        return False

    def key_show_mesh(self, vis):
        """Show only mesh."""
        print("Switching to mesh view...")
        vis.clear_geometries()
        vis.add_geometry(self.mesh)
        vis.add_geometry(self.coordinate_frame)
        self.current_mode = "mesh"
        return False

    def key_show_both(self, vis):
        """Show both point cloud and mesh."""
        print("Switching to combined view...")
        vis.clear_geometries()
        vis.add_geometry(self.point_cloud)
        vis.add_geometry(self.mesh)
        vis.add_geometry(self.coordinate_frame)
        self.current_mode = "both"
        return False

    def key_regenerate_points(self, vis):
        """Regenerate point cloud with new random points."""
        print("Regenerating point cloud...")

        # Generate new random points (torus shape)
        n_points = np.random.randint(1000, 3000)
        R = 2.0  # Major radius
        r = 0.5  # Minor radius

        u = np.random.uniform(0, 2*np.pi, n_points)
        v = np.random.uniform(0, 2*np.pi, n_points)

        x = (R + r * np.cos(v)) * np.cos(u)
        y = (R + r * np.cos(v)) * np.sin(u)
        z = r * np.sin(v)

        points = np.column_stack([x, y, z])

        # Create rainbow colors based on angles
        colors = np.zeros_like(points)
        colors[:, 0] = (u / (2*np.pi))  # Red based on u angle
        colors[:, 1] = (v / (2*np.pi))  # Green based on v angle
        colors[:, 2] = 0.8  # Constant blue

        # Update point cloud
        self.point_cloud.points = o3d.utility.Vector3dVector(points)
        self.point_cloud.colors = o3d.utility.Vector3dVector(colors)

        # Update visualization
        vis.update_geometry(self.point_cloud)

        print(f"✓ Generated {n_points} new points (torus shape)")
        return False

    def key_change_colors(self, vis):
        """Change point cloud colors."""
        print("Changing point cloud colors...")

        points = np.asarray(self.point_cloud.points)
        n_points = len(points)

        # Cycle through different color schemes
        color_schemes = [
            lambda p: np.random.rand(len(p), 3),  # Random colors
            lambda p: np.abs(p),  # Position-based colors
            lambda p: np.tile([1, 0, 0], (len(p), 1)),  # All red
            lambda p: np.tile([0, 1, 0], (len(p), 1)),  # All green
            lambda p: np.tile([0, 0, 1], (len(p), 1)),  # All blue
            lambda p: np.column_stack([np.linspace(0, 1, len(p)),
                                     np.linspace(1, 0, len(p)),
                                     np.ones(len(p)) * 0.5])  # Gradient
        ]

        # Pick random color scheme
        scheme = np.random.choice(color_schemes)
        colors = scheme(points)

        # Normalize colors if needed
        colors = np.clip(colors, 0, 1)

        self.point_cloud.colors = o3d.utility.Vector3dVector(colors)
        vis.update_geometry(self.point_cloud)

        print("✓ Colors updated")
        return False

    def key_increase_point_size(self, vis):
        """Increase point size."""
        self.point_size = min(self.point_size + 1.0, 20.0)
        render_option = vis.get_render_option()
        render_option.point_size = self.point_size
        print(f"Point size: {self.point_size}")
        return False

    def key_decrease_point_size(self, vis):
        """Decrease point size."""
        self.point_size = max(self.point_size - 1.0, 1.0)
        render_option = vis.get_render_option()
        render_option.point_size = self.point_size
        print(f"Point size: {self.point_size}")
        return False

    def key_toggle_animation(self, vis):
        """Toggle animation mode."""
        self.animation_running = not self.animation_running
        if self.animation_running:
            print("Animation started - press A again to stop")
        else:
            print("Animation stopped")
        return False

    def key_reset_view(self, vis):
        """Reset camera view."""
        print("Resetting camera view...")
        vis.reset_view_point(True)
        return False

    def key_change_background(self, vis):
        """Change background color."""
        backgrounds = [
            [0.05, 0.05, 0.1],  # Dark blue
            [0.1, 0.1, 0.1],    # Dark gray
            [0.0, 0.0, 0.0],    # Black
            [1.0, 1.0, 1.0],    # White
            [0.1, 0.05, 0.05],  # Dark red
            [0.05, 0.1, 0.05],  # Dark green
        ]

        render_option = vis.get_render_option()
        current_bg = render_option.background_color

        # Find next background
        for i, bg in enumerate(backgrounds):
            if np.allclose(current_bg, bg, atol=0.01):
                next_bg = backgrounds[(i + 1) % len(backgrounds)]
                render_option.background_color = np.array(next_bg)
                print(f"Background changed to: {next_bg}")
                return False

        # Default to first background if current not found
        render_option.background_color = np.array(backgrounds[0])
        print(f"Background changed to: {backgrounds[0]}")
        return False

    def key_save_screenshot(self, vis):
        """Save screenshot."""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{timestamp}.png"
        vis.capture_screen_image(filename)
        print(f"Screenshot saved as: {filename}")
        return False

    def key_quit(self, vis):
        """Quit application."""
        print("Quitting application...")
        return True  # This will close the visualizer

    def update_animation(self):
        """Update animation if running."""
        if not self.animation_running:
            return

        # Rotate the mesh
        rotation_matrix = self.mesh.get_rotation_matrix_from_xyz([0.01, 0.02, 0.005])
        self.mesh.rotate(rotation_matrix, center=(0, 0, 0))

        # Animate point cloud colors
        points = np.asarray(self.point_cloud.points)
        if len(points) > 0:
            t = time.time()
            colors = np.zeros_like(points)
            colors[:, 0] = 0.5 + 0.5 * np.sin(t + points[:, 0])  # Red wave
            colors[:, 1] = 0.5 + 0.5 * np.sin(t + points[:, 1] + np.pi/3)  # Green wave
            colors[:, 2] = 0.5 + 0.5 * np.sin(t + points[:, 2] + 2*np.pi/3)  # Blue wave

            self.point_cloud.colors = o3d.utility.Vector3dVector(colors)

        # Update geometries
        self.vis.update_geometry(self.point_cloud)
        self.vis.update_geometry(self.mesh)

    def run(self):
        """Run the visualization loop."""
        print("\nStarting visualization...")
        print("Press 'H' for help with keyboard controls")
        print("Close window or press 'Q' to exit")

        # Main visualization loop
        try:
            while True:
                # Update animation if running
                self.update_animation()

                # Poll events and update renderer
                if not self.vis.poll_events():
                    break
                self.vis.update_renderer()

                # Small delay to prevent excessive CPU usage
                time.sleep(0.016)  # ~60 FPS

        except KeyboardInterrupt:
            print("\nKeyboard interrupt received")

        print("Cleaning up...")
        self.vis.destroy_window()


def main():
    """Main function."""
    print("Simple Open3D Visualizer with Key Callbacks")
    print("=" * 50)

    # Check Open3D version
    print(f"Open3D version: {o3d.__version__}")

    # Create and run visualizer
    visualizer = SimpleVisualizer()

    try:
        # Setup
        visualizer.create_initial_geometry()
        visualizer.setup_visualizer()
        visualizer.register_key_callbacks()

        # Show initial help
        visualizer.key_help(None)

        # Run visualization
        visualizer.run()

        print("✓ Visualization completed successfully")

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
