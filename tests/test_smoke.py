"""Fast smoke tests — no render heads, no network, no repo writes (tmp_path only).

    uv run pytest            # from the repo root

They guard the module split (mndv_host / mndv_display / mndv_render), the kind->renderer
routing, the ZMQ command table vs docs/zmq_protocol.md, and the dataset build/load path.
The full host -> heads -> image round trip is tests/e2e_heads.py (spawns real heads).
"""
import inspect
import os
import re
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


@pytest.fixture(scope="session")
def qapp():
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _public_methods(cls):
    return {n for n, v in vars(cls).items() if inspect.isfunction(v)}


# --------------------------------------------------------------------------- host

def test_host_imports():
    import image_display_client  # noqa: F401
    import mndv  # noqa: F401


def test_mainwindow_mixins_do_not_shadow_each_other():
    """A method defined in two mixins would silently shadow by MRO order."""
    import mndv
    from mndv_host.clients import ClientsMixin
    from mndv_host.controls import ControlsMixin
    from mndv_host.data_io import DataMixin
    from mndv_host.filters import FiltersMixin
    from mndv_host.panel import PanelMixin
    mixins = [ClientsMixin, FiltersMixin, PanelMixin, ControlsMixin, DataMixin]
    assert all(m in mndv.MainWindow.__mro__ for m in mixins)
    seen = {}
    for m in mixins + [mndv.MainWindow]:
        for name in _public_methods(m):
            assert name not in seen, f"{name} defined in both {seen[name]} and {m.__name__}"
            seen[name] = m.__name__


# ------------------------------------------------------------------------ display

def test_every_kind_has_a_renderer():
    import display_client
    from mndv_constants import KIND_RENDERERS
    dispatch = display_client._build_dispatch()
    assert set(dispatch) == set(KIND_RENDERERS)


def test_renderers_construct_empty(qapp):
    import display_client
    for kind, cls in display_client._build_dispatch().items():
        w = cls()
        assert w is not None, kind
        w.deleteLater()


# ------------------------------------------------------------------- render head

class _RecordingDispatcher:
    def __init__(self):
        self.names = {}

    def register(self, name, fn):
        assert name not in self.names, f"duplicate command {name}"
        self.names[name] = fn


def test_render_commands_registered_and_documented():
    from mndv_render.commands import CommandsMixin
    stub = type("Stub", (CommandsMixin,), {})()
    stub._dispatcher = _RecordingDispatcher()
    stub._register_command_handlers()
    registered = {fn.__name__ for fn in stub._dispatcher.names.values()}
    handlers = {n for n in _public_methods(CommandsMixin) if n.startswith("_cmd_")}
    assert handlers == registered, f"unregistered handlers: {handlers - registered}"
    doc = (REPO / "docs" / "zmq_protocol.md").read_text(encoding="utf-8")
    undocumented = [c for c in stub._dispatcher.names if not re.search(rf"\b{c}\b", doc)]
    assert not undocumented, f"add to docs/zmq_protocol.md: {undocumented}"


def test_render_client_imports():
    # Fresh interpreter: on Windows, Open3D 0.20 fails to load ("DLL initialization routine failed") once PyQt6
    # is imported in the same process — which the host tests above do. Heads never import Qt for this reason.
    import subprocess
    code = ("import mndv_cli\n"
            "from mndv_render.commands import CommandsMixin\n"
            "from mndv_render.picking import PickingMixin\n"
            "assert issubclass(mndv_cli.Open3DRenderClient, (CommandsMixin, PickingMixin))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
    if r.returncode != 0 and "No module named 'open3d'" in r.stderr:
        pytest.skip("open3d not installed")
    assert r.returncode == 0, r.stderr[-2000:]


# ----------------------------------------------------------------------- datasets

def _no_mnist(*a, **k):
    raise RuntimeError("MNIST download disabled in tests")


def test_example_dataset_build_and_load(tmp_path, monkeypatch):
    import example_datasets
    import mndv_data as nd
    # MNIST examples need an OpenML download; the generator skips them on error.
    monkeypatch.setattr(example_datasets, "load_mnist_umap", _no_mnist)
    monkeypatch.setattr(example_datasets, "load_mnist_pixels", _no_mnist)
    created = example_datasets.generate_example_datasets(
        tmp_path, extra_dim=6, n_rot=2, n_steps=4, n_points=200, log_fn=lambda m: None,
        examples=['cube'])
    assert created == ['cube_3D_1H', 'cube_4D_1H', 'cube_5D_1H', 'cube_6D_1H']   # 3/4/5D + extra, 1 head
    ds_dir = tmp_path / 'cube_6D_1H'
    data = nd.load_dataset_nd(ds_dir)
    assert data["n_heads"] == 1 and data["n_dims"] == 6
    info = nd.load_frames_info(ds_dir)
    assert 1 in info
    frames_dir = nd.get_frames_subdir(ds_dir, 1)
    assert list(frames_dir.glob("h000_*.pkl")), "no frames for head 0"
