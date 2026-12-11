"""Installation self-check for mNDV (run by install.bat / install.sh).

    python mndv_check.py --host      # Qt host + display-client imports
    python mndv_check.py --render    # Open3D offscreen render of a tiny point cloud
"""
import argparse
import importlib
import sys

_keep_alive = []  # keep the renderer until hard_exit (older Open3D crashed when one was destroyed; see mndv_cli.py)


def check_host():
    for mod in ('numpy', 'zmq', 'yaml', 'matplotlib', 'datatour', 'PyQt6.QtWidgets',
                'scipy', 'sklearn', 'PIL', 'mndv_data'):
        importlib.import_module(mod)
        print(f"  ok  import {mod}")


def check_render():
    import numpy as np
    import open3d as o3d
    rendering = o3d.visualization.rendering
    print(f"  ok  import open3d {o3d.__version__}")

    renderer = rendering.OffscreenRenderer(64, 64)
    _keep_alive.append(renderer)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.random.rand(200, 3) - 0.5))
    pc.paint_uniform_color([1.0, 1.0, 1.0])
    mat = rendering.MaterialRecord()
    mat.shader = 'defaultUnlit'
    mat.point_size = 5.0
    renderer.scene.set_background([0, 0, 0, 1])
    renderer.scene.add_geometry('pc', pc, mat)
    renderer.setup_camera(60.0, [0, 0, 0], [0, 0, 3], [0, 1, 0])
    img = np.asarray(renderer.render_to_image())
    if img.max() == 0:
        raise RuntimeError("Open3D offscreen render produced an empty image")
    print(f"  ok  Open3D offscreen render {img.shape}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--host', action='store_true', help='check host/display dependencies')
    p.add_argument('--render', action='store_true', help='check Open3D offscreen rendering')
    a = p.parse_args()
    if not (a.host or a.render):
        a.host = a.render = True
    print(f"mNDV self-check, Python {sys.version.split()[0]} on {sys.platform}")
    try:
        # Render first: on Windows, Open3D 0.20 fails to load ("DLL initialization routine failed")
        # once PyQt6 is imported in the same process. Render heads never import Qt.
        if a.render:
            check_render()
        if a.host:
            check_host()
    except Exception as e:
        print(f"  FAIL {type(e).__name__}: {e}")
        return 1
    print("  all checks passed")
    return 0


if __name__ == '__main__':
    code = main()
    from mndv_cli_utils import hard_exit
    hard_exit(code)  # skip interpreter teardown (Open3D renderer destructor segfaults; Windows exit code)
