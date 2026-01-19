"""
Test: Open3D OffscreenRenderer + Open3DScene API - HEADLESS CLI mode.

No Qt, just render point cloud to frame.png and exit.
v3.6.test_cli
"""

import os
import numpy as np
import open3d as o3d

N_POINTS = 10_000
WIDTH = 800
HEIGHT = 600


def create_test_pointcloud():
    """Create a simple test point cloud."""
    xyz = np.random.rand(N_POINTS, 3) * 10 - 5  # Center around origin
    colors = np.random.rand(N_POINTS, 3)  # Random RGB colors

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    cloud.colors = o3d.utility.Vector3dVector(colors)
    return cloud


def render_to_file(cloud, filepath="frame.png", width=WIDTH, height=HEIGHT):
    """Render point cloud to file using OffscreenRenderer."""

    print(f"[TEST] Creating OffscreenRenderer {width}x{height}...")
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    print(f"[TEST] Renderer created: {renderer}")

    print("[TEST] Getting scene...")
    scene = renderer.scene
    print(f"[TEST] Scene: {scene}")

    # Set background
    scene.set_background([0.1, 0.1, 0.1, 1.0])
    print("[TEST] Background set")

    # Create material
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultUnlit"
    material.point_size = 5.0
    print("[TEST] Material created")

    # Add geometry
    scene.add_geometry("cloud", cloud, material)
    print(f"[TEST] Geometry added: {len(cloud.points)} points")

    # Setup camera
    bbox = cloud.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    print(f"[TEST] BBox center: {center}")

    # Camera position - looking at center from a distance
    distance = 15.0
    eye = center + np.array([0, 5, distance])
    up = [0, 1, 0]
    scene.camera.look_at(center, eye, up)
    print(f"[TEST] Camera set: eye={eye}, center={center}")

    # Render
    print("[TEST] Rendering...")
    img = renderer.render_to_image()

    # Log stats
    img_array = np.asarray(img)
    print(f"[TEST] Image: shape={img_array.shape}, dtype={img_array.dtype}, "
          f"min={img_array.min()}, max={img_array.max()}")

    # Save
    print(f"[TEST] Saving to {filepath}...")
    o3d.io.write_image(filepath, img)
    print(f"[TEST] DONE: {filepath}")

    return img_array


def main():
    print("=" * 60)
    print("Open3D OffscreenRenderer HEADLESS Test v3.6.test_cli")
    print("=" * 60)
    print(f"Open3D version: {o3d.__version__}")
    print()

    # Check if rendering module exists
    has_rendering = hasattr(o3d.visualization, 'rendering')
    print(f"[CHECK] Has o3d.visualization.rendering: {has_rendering}")

    if not has_rendering:
        print("[FAIL] rendering module not available!")
        print("\nAvailable in o3d.visualization:")
        for attr in dir(o3d.visualization):
            if not attr.startswith('_'):
                print(f"  - {attr}")
        return

    print()

    # Create point cloud
    print("[TEST] Creating test point cloud...")
    cloud = create_test_pointcloud()
    print(f"[TEST] Created: {len(cloud.points)} points")

    # Render to file
    render_to_file(cloud, "frame.png")


if __name__ == "__main__":
    main()
