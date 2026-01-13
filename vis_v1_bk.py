"""Visualize multiple arrays of n-D scatter plot using Open3D and PySimpleGUI."""

import numpy as np
import open3d as o3d
import PySimpleGUI as sg
from time import time as timer

# ...existing code for create_spheres, create_pointcloud, update_pointcloud...
def create_spheres(points):
    """Create a list of Open3D geometries (spheres) from points with xyzsc."""
    geometries = []
    for x, y, z, s, c in points:
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=float(s), resolution=4)
    # Create the PySimpleGUI layout with a Canvas for Open3D

        [sg.Canvas(key="O3D_CANVAS", size=(1200, 900))],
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

    window = sg.Window(
        "Open3D XYZSC Viewer",
        layout,
        finalize=True,
        resizable=True,
        element_justification="center",
    )

    # Create Open3D visualizer and embed it in the PySimpleGUI Canvas
    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name="Open3D",
        width=1200,
        height=900,
        visible=True,
        window_uid=0
    )

    # Try to embed the Open3D window into the PySimpleGUI Canvas (Windows only)
    try:
        import ctypes
        import platform
        if platform.system() == "Windows":
            # Get the HWND for the Open3D window
            import pygetwindow as gw
            import time
            time.sleep(0.5)
            windows = gw.getWindowsWithTitle("Open3D")
            if windows:
                o3d_hwnd = windows[0]._hWnd
                canvas_elem = window["O3D_CANVAS"]
                canvas_widget = canvas_elem.TKCanvas.winfo_id()
                ctypes.windll.user32.SetParent(o3d_hwnd, canvas_widget)
    except Exception:
        pass  # Fallback: Open3D window will be separate

    ctr = vis.get_view_control()
    if hasattr(ctr, "convert_to_orthogonal"):
        ctr.convert_to_orthogonal()
    render_option = vis.get_render_option()
    render_option.point_show_normal = True
    render_option.point_size = float(np.mean(xyzsc_list[0][:, 3]) * 100) * 2

    idx = 0
    pc = create_pointcloud(xyzsc_list[idx])
    vis.add_geometry(pc)
    vis.poll_events()
    vis.update_renderer()
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="Open3D", width=1200, height=900, visible=True)  # <-- set visible=True
    ctr = vis.get_view_control()
    if hasattr(ctr, "convert_to_orthogonal"):
        ctr.convert_to_orthogonal()
    render_option = vis.get_render_option()
    render_option.point_show_normal = True
    render_option.point_size = float(np.mean(xyzsc_list[0][:, 3]) * 100) * 2

    idx = 0
    pc = create_pointcloud(xyzsc_list[idx])
    vis.add_geometry(pc)
    vis.poll_events()
    vis.update_renderer()

    # Remove embedding logic, just use two windows for reliability
    layout = [
        [
            sg.Text("Select array:", font=("Any", 18)),
            sg.Slider(
# ...existing code for main() and __main__...
                orientation="h",
                size=(60, 30),
                key="SLIDER",
                enable_events=True,
                resolution=1,
                disable_number_display=True,
                font=("Any", 18),
            ),
            sg.Button("Show", size=(10, 2), font=("Any", 18)),
            sg.Button("Exit", size=(10, 2), font=("Any", 18)),
        ],
    ]
    window = sg.Window("Open3D XYZSC Viewer", layout, finalize=True)

    while True:
        event, values = window.read(timeout=100)
        if event in (sg.WIN_CLOSED, "Exit"):
            break
        new_idx = int(values["SLIDER"])
        if new_idx != idx or event == "Show":
            idx = new_idx
            arr = xyzsc_list[idx]
            v_arr = (xyzsc_list[(idx+1)%len(xyzsc_list)]-xyzsc_list[idx])[:, :3]
            update_pointcloud(pc, arr, v_arr)
            render_option.point_size = float(np.mean(arr[:, 3]) * 100) * 2
            vis.update_geometry(pc)
            vis.poll_events()
            vis.update_renderer()
        vis.poll_events()
        vis.update_renderer()
    vis.destroy_window()
    window.close()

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
