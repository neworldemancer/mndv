"""End-to-end smoke test: host UI -> render heads -> images, no clicks needed.

Runs the real MainWindow offscreen, generates tiny example datasets into a scratch
dir inside the repo (heads resolve frame paths relative to the repo root), loads one,
waits until every head registered and sent an image, does a point query, then shuts
everything down and removes the scratch dir.

Heads are spawned exactly as in normal use: WSL on Windows, native on macOS/Linux.

    uv run python tests/e2e_heads.py [--heads 2] [--stereo] [--timeout 120]

Exit 0 = pass. Host log goes to logs/e2e_host.log (logs/host.log is left alone);
note that logs/client_*.{log,out} and display logs ARE overwritten — run it in a
worktree (see CLAUDE.md "Isolated tasks") if you need to keep the current logs.
"""
import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # inherited by display clients too
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from PyQt6.QtCore import QTimer                       # noqa: E402
from PyQt6.QtWidgets import QApplication, QDialog     # noqa: E402

import example_datasets                               # noqa: E402
import mndv                                           # noqa: E402
import mndv_host.data_io as data_io                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--heads', type=int, default=2)
    ap.add_argument('--stereo', action='store_true', help='1-head dataset in 2 stereo views')
    ap.add_argument('--timeout', type=float, default=120)
    ap.add_argument('--port', type=int, default=5571)
    args = ap.parse_args()
    n_heads = 1 if args.stereo else args.heads
    n_views = 2 if args.stereo else n_heads

    (REPO / 'logs').mkdir(exist_ok=True)
    log = logging.getLogger('host')
    log.setLevel(logging.DEBUG)
    fh = logging.FileHandler(REPO / 'logs' / 'e2e_host.log', mode='w', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s [E2E-HOST] %(levelname)s: %(message)s'))
    log.addHandler(fh)
    mndv.log = log

    def no_mnist(*a, **k):                 # skip the OpenML download (generator catches it)
        raise RuntimeError("MNIST disabled in e2e")
    example_datasets.load_mnist_umap = example_datasets.load_mnist_pixels = no_mnist

    scratch = REPO / 'scratch_e2e'
    shutil.rmtree(scratch, ignore_errors=True)
    created = example_datasets.generate_example_datasets(
        scratch, n_dims=4, n_heads=n_heads, n_rot=2, n_steps=10, n_points=300,
        log_fn=lambda m: None)
    ds_dir = scratch / created[0]
    print(f"dataset: {ds_dir.name} ({len(created)} generated)")

    class AutoDialog:                      # stands in for the modal frames picker
        def __init__(self, *a, **k): pass
        def exec(self): return QDialog.DialogCode.Accepted
        def get_result(self): return (1, 2, 10, False, args.stereo)
    data_io.DatasetDialog = AutoDialog

    images, responses = {}, {}

    class Window(mndv.MainWindow):
        def _on_image_received(self, client_id, img_bytes, shape, render_ms):
            images[client_id] = shape
            super()._on_image_received(client_id, img_bytes, shape, render_ms)

        def _on_response_received(self, client_id, response):
            if 'point_index' in response:
                responses[client_id] = response
            super()._on_response_received(client_id, response)

    app = QApplication(sys.argv)
    win = Window(port=args.port)
    win.show()
    t0 = time.time()
    state = {'loaded': False, 'queried': False, 'result': None}

    def tick():
        el = time.time() - t0
        if not state['loaded'] and el > 2:
            state['loaded'] = True
            win._load_dataset(ds_dir)
        elif state['loaded'] and not state['queried'] and len(images) >= n_views:
            state['queried'] = True
            win.zmq_thread.send_command(0, {'cmd': 'QUERY_POINT', 'x': 10, 'y': 10})
        elif state['queried'] and responses:
            state['result'] = 0
        elif el > args.timeout:
            state['result'] = 1
        if state['result'] is not None:
            print(f"views={n_views} images_from={sorted(images)} shapes={list(images.values())} "
                  f"query={responses.get(0)} t={el:.1f}s")
            timer.stop()
            win.close()
            app.quit()

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(250)
    app.exec()
    shutil.rmtree(scratch, ignore_errors=True)
    print("PASS" if state['result'] == 0 else f"FAIL (see logs/e2e_host.log, logs/client_*.out)")
    sys.exit(state['result'] or 0)


if __name__ == '__main__':
    main()
