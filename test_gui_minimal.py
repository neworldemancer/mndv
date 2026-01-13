"""Minimal Open3D GUI test to check if GUI modules are available."""

import numpy as np
import open3d as o3d

def test_basic_open3d():
    """Test basic Open3D functionality without GUI."""
    print("Testing basic Open3D...")

    # Create a simple point cloud
    n_points = 1000
    points = np.random.rand(n_points, 3)
    colors = np.random.rand(n_points, 3)

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points)
    pc.colors = o3d.utility.Vector3dVector(colors)

    print(f"Created point cloud with {len(pc.points)} points")
    return pc

def test_traditional_visualizer(pc):
    """Test traditional Open3D visualizer."""
    print("Testing traditional visualizer...")

    vis = o3d.visualization.Visualizer()
    vis.create_window("Traditional Visualizer Test", width=800, height=600)
    vis.add_geometry(pc)

    # Set render options
    render_option = vis.get_render_option()
    render_option.background_color = np.array([0.1, 0.1, 0.1])
    render_option.point_size = 3.0

    print("Traditional visualizer window created successfully!")
    vis.run()
    vis.destroy_window()

def test_gui_availability():
    """Test if GUI modules are available."""
    print("Testing GUI module availability...")

    try:
        import open3d.visualization.gui as gui
        import open3d.visualization.rendering as rendering
        print("✓ GUI modules imported successfully!")
        return True
    except ImportError as e:
        print(f"✗ GUI modules not available: {e}")
        return False

def test_minimal_gui(pc):
    """Test minimal GUI application."""
    print("Testing minimal GUI application...")

    try:
        import open3d.visualization.gui as gui
        import open3d.visualization.rendering as rendering

        # Create application
        app = gui.Application.instance
        app.initialize()

        # Create window
        window = app.create_window("Minimal GUI Test", 800, 600)

        # Create scene widget
        scene_widget = gui.SceneWidget()
        scene_widget.scene = rendering.Open3DScene(window.renderer)

        # Add point cloud to scene
        material = rendering.MaterialRecord()
        material.point_size = 3.0
        scene_widget.scene.add_geometry("pointcloud", pc, material)

        # Set up camera
        bounds = pc.get_axis_aligned_bounding_box()
        scene_widget.setup_camera(60, bounds, bounds.get_center())
        scene_widget.scene.set_background([0.1, 0.1, 0.1, 1.0])

        # Create simple control panel
        panel = gui.Vert(0, gui.Margins(10, 10, 10, 10))

        title = gui.Label("Minimal GUI Test")
        title.text_color = gui.Color(1, 1, 1)
        panel.add_child(title)

        exit_button = gui.Button("Exit")
        exit_button.set_on_clicked(lambda: app.quit())
        panel.add_child(exit_button)

        # Layout function
        def on_layout(layout_context):
            r = layout_context.available_rect
            panel_width = 200

            scene_widget.frame = gui.Rect(r.x, r.y, r.width - panel_width, r.height)
            panel.frame = gui.Rect(r.width - panel_width, r.y, panel_width, r.height)

        # Set up window
        window.set_on_layout(on_layout)
        window.add_child(scene_widget)
        window.add_child(panel)

        print("✓ Minimal GUI created successfully!")
        print("Close the window to continue...")

        # Run application
        app.run()

        return True

    except Exception as e:
        print(f"✗ GUI test failed: {e}")
        return False

def main():
    """Main test function."""
    print("Open3D version:", o3d.__version__)
    print("=" * 50)

    # Test 1: Basic Open3D functionality
    try:
        pc = test_basic_open3d()
        print("✓ Basic Open3D test passed")
    except Exception as e:
        print(f"✗ Basic Open3D test failed: {e}")
        return

    print("=" * 50)

    # Test 2: GUI availability
    gui_available = test_gui_availability()

    print("=" * 50)

    if gui_available:
        # Test 3: Minimal GUI
        gui_success = test_minimal_gui(pc)

        if gui_success:
            print("+ All tests passed! GUI is working.")
        else:
            print("x GUI test failed, falling back to traditional visualizer...")
            test_traditional_visualizer(pc)
    else:
        print("GUI not available, testing traditional visualizer...")
        test_traditional_visualizer(pc)

if __name__ == "__main__":
    main()
