"""Visualize multiple arrays of n-D scatter plot using Open3D native GUI."""

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering


def create_spheres(points):
    """Create a list of Open3D geometries (spheres) from points with xyzsc."""
    geometries = []
    for x, y, z, s, c in points:
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=float(s), resolution=4)


        mesh.translate([float(x), float(y), float(z)])
        # Interpret c as either int or tuple
        if isinstance(c, np.float32 | np.float64):
            c = int(c)
        if isinstance(c, int | np.integer):
            # Assume c is packed RGB int
            r = ((int(c) >> 16) & 255) / 255.0
            g = ((int(c) >> 8) & 255) / 255.0
            b = (int(c) & 255) / 255.0
            color = [r, g, b]
        else:
            # Assume c is iterable of 3 floats 0..1
            color = list(c)
        mesh.paint_uniform_color(color)
        geometries.append(mesh)
    return geometries

def create_pointcloud(points):
    """Create an Open3D PointCloud from points with xyzsc."""
    pc = o3d.geometry.PointCloud()
    xyz = np.asarray(points[:, :3], dtype=np.float32)
    #print(xyz.shape, xyz.dtype, xyz.min(), xyz.max(), xyz[0])
    pc.points = o3d.utility.Vector3dVector(xyz)
    #pc.normals = o3d.utility.Vector3dVector(np.ones_like(xyz))  # Dummy normals
    pc.normals = o3d.utility.Vector3dVector(-xyz)  # Dummy normals

    # Handle color
    c = points[:, 4]
    if isinstance(c[0], np.float32 | np.float64):
        c = c.astype(np.int32)
    if np.issubdtype(c.dtype, np.integer):
        # Assume packed RGB int
        r = ((c.astype(np.uint32) >> 16) & 255) / 255.0
        g = ((c.astype(np.uint32) >> 8) & 255) / 255.0
        b = (c.astype(np.uint32) & 255) / 255.0
        colors = np.stack([r, g, b], axis=1)
    else:
        # Assume already Nx3
        colors = np.array(list(c), dtype=np.float32)
    #print(colors.shape, colors.dtype, colors.min(), colors.max(), colors[0])
    pc.colors = o3d.utility.Vector3dVector(colors)
    return pc

def update_pointcloud(pc, points, vecs):
    """Update an existing PointCloud's points and colors."""
    xyz = np.asarray(points[:, :3], dtype=np.float32)
    pc.points = o3d.utility.Vector3dVector(xyz)
    pc.normals = o3d.utility.Vector3dVector(vecs)  # Dummy normals
    c = points[:, 4]
    if isinstance(c[0], np.float32 | np.float64):
        c = c.astype(np.int32)

    if np.issubdtype(c.dtype, np.integer):
        r = ((c.astype(np.uint32) >> 16) & 255) / 255.0
        g = ((c.astype(np.uint32) >> 8) & 255) / 255.0
        b = (c.astype(np.uint32) & 255) / 255.0
        colors = np.stack([r, g, b], axis=1)
    else:
        colors = np.array(list(c), dtype=np.float32)
    pc.colors = o3d.utility.Vector3dVector(colors)

def vis_app(xyzsc_list):
    """Main app function to visualize arrays of xyzsc using native Open3D GUI."""

    # Create the application and main window
    app = gui.Application.instance
    app.initialize()

    window = app.create_window("Open3D XYZSC Viewer", 1400, 900)
    scene_widget = gui.SceneWidget()
    scene_widget.scene = rendering.Open3DScene(window.renderer)

    # Create initial point cloud
    idx = 0
    pc = create_pointcloud(xyzsc_list[idx])
    scene_widget.scene.add_geometry("pointcloud", pc, rendering.MaterialRecord())

    # Set up camera and rendering options
    bounds = pc.get_axis_aligned_bounding_box()
    scene_widget.setup_camera(60, bounds, bounds.get_center())
    scene_widget.scene.set_background([0.1, 0.1, 0.1, 1.0])  # Dark background

    # Create control panel
    panel = gui.Vert(0, gui.Margins(10, 10, 10, 10))

    # Title
    title = gui.Label("Array Selector")
    title.text_color = gui.Color(1, 1, 1)
    panel.add_child(title)

    # Slider
    slider = gui.Slider(gui.Slider.INT)
    slider.set_limits(0, len(xyzsc_list) - 1)
    slider.int_value = 0
    panel.add_child(slider)

    # Slider value label
    slider_label = gui.Label(f"Array: {idx}")
    slider_label.text_color = gui.Color(1, 1, 1)
    panel.add_child(slider_label)

    # Point size slider
    point_size_label = gui.Label("Point Size:")
    point_size_label.text_color = gui.Color(1, 1, 1)
    panel.add_child(point_size_label)

    point_size_slider = gui.Slider(gui.Slider.DOUBLE)
    point_size_slider.set_limits(1.0, 20.0)
    point_size_slider.double_value = float(np.mean(xyzsc_list[0][:, 3]) * 100) * 2
    panel.add_child(point_size_slider)

    # Show normals checkbox
    show_normals_cb = gui.Checkbox("Show Normals")
    show_normals_cb.checked = True
    panel.add_child(show_normals_cb)

    # Exit button
    exit_button = gui.Button("Exit")
    panel.add_child(exit_button)

    # Event handlers
    def on_slider_changed(value):
        nonlocal idx
        new_idx = int(value)
        if new_idx != idx:
            idx = new_idx
            arr = xyzsc_list[idx]
            v_arr = (xyzsc_list[(idx+1)%len(xyzsc_list)]-xyzsc_list[idx])[:, :3]
            update_pointcloud(pc, arr, v_arr)
            scene_widget.scene.remove_geometry("pointcloud")
            scene_widget.scene.add_geometry("pointcloud", pc, rendering.MaterialRecord())
            slider_label.text = f"Array: {idx}"

            # Update point size based on current array
            new_point_size = float(np.mean(arr[:, 3]) * 100) * 2
            point_size_slider.double_value = new_point_size

    def on_point_size_changed(value):
        material = rendering.MaterialRecord()
        material.point_size = float(value)
        scene_widget.scene.modify_geometry_material("pointcloud", material)

    def on_show_normals_changed(checked):
        material = rendering.MaterialRecord()
        material.point_size = point_size_slider.double_value
        scene_widget.scene.modify_geometry_material("pointcloud", material)

    def on_exit():
        app.quit()

    # Connect event handlers
    slider.set_on_value_changed(on_slider_changed)
    point_size_slider.set_on_value_changed(on_point_size_changed)
    show_normals_cb.set_on_checked(on_show_normals_changed)
    exit_button.set_on_clicked(on_exit)

    # Layout
    window.set_on_layout(lambda layout_context: layout_gui(layout_context, scene_widget, panel))
    window.add_child(scene_widget)
    window.add_child(panel)

    # Run the application
    app.run()

def layout_gui(layout_context, scene, panel):
    """Layout function for the GUI."""
    r = layout_context.available_rect
    panel_width = 250

    # Scene takes most of the space
    scene.frame = gui.Rect(r.x, r.y, r.width - panel_width, r.height)

    # Panel on the right
    panel.frame = gui.Rect(r.width - panel_width, r.y, panel_width, r.height)

def main():
    """Test dummy data visualization."""
    n = 100000
    xyz = np.random.rand(n, 3) * 10
    s = np.random.rand(n, 1) * 0.5 + 0.1
    s *= 0.1
    c = np.random.randint(0, 0xFFFFFF, size=(n, 1))

    xyzsc_list = []
    n_r = 15
    for phi in np.linspace(0, 2*np.pi*n_r, 90*n_r):
        # rotate around z-axis the xyz:
        rot = np.array([[np.cos(phi), -np.sin(phi), 0],
                        [np.sin(phi),  np.cos(phi), 0],
                        [0,            0,           1]])

        xyz_rot = xyz @ rot.T

        arr = np.hstack((xyz_rot, s, c))

        xyzsc_list.append(arr)

    vis_app(xyzsc_list)

if __name__ == "__main__":
    # print o3d version
    print("Open3D version:", o3d.__version__)
    main()
