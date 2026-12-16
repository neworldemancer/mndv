# Changelog

All notable changes to mNDV — Multi-space Native-Dimensional Visualizer are documented in this file.

## Releases

| Version | Date       | Highlights |
|---------|------------|------------|
| v3.8.0  | 2026-12-16 | **Native everywhere** — Open3D 0.20, render heads as local processes on Windows/macOS/Linux; WSL removed; includes the v3.7.16 modular layout; Generate Examples dialog; CVAE experiment; profiler; named **mNDV — Multi-space Native-Dimensional Visualizer** |
| v3.7.16 | 2026-12-09 | **Modular layout** — `mndv.py` / `display_client.py` / `mndv_cli.py` split into `mndv_host/`, `mndv_display/`, `mndv_render/` (pure move); pytest smoke suite + `tests/e2e_heads.py`; worktree workflow for isolated tasks |
| v3.7.15 | 2026-12-09 | **One-script install per OS** — `install.bat` (Win host `.venv` + WSL `.venv-wsl`) / `install.sh` (macOS/Linux/WSL), uv-only (`pyproject.toml` + `uv.lock` with full deps), `mndv_check.py` self-check; render heads spawn natively on macOS/Linux |
| v3.7.14 | 2026-06-12 | **Stereo parallax** — load a 1-head dataset as 2 viewports; depth-dependent horizontal shift `x' = x + eye·scale·(z−z0)` per eye, Display-tab `Parallax` slider (−0.1..+0.1). `DatasetDialog` stereo checkbox (1-head only); host display-vs-data head mapping; `SET_PARALLAX` / `SET_PARALLAX_EYE` |
| v3.7.13 | 2026-06-11 | **Generate Examples** button + `example_datasets.py`: canonical `datatour` shapes as `<name>_<N>D_<H>H` datasets (4 scaled layers, ~10° rotation field, distance charge); `build_frames(rot_seed=...)` for identical per-head projections |
| v3.7.12 | 2026-05-04 | Field modifier `force_max1` — per-head max-norm = 1 normalization; frame-invariant since `uvz` carries complementary depth |
| v3.7.11 | 2026-05-04 | Time-series renderer: charge curve subplot + head-activity strip + layer/head sliders (mirrors text renderer); rank/charge helpers refactored into `BaseRenderer` |
| v3.7.10 | 2026-05-01 | Text renderer: head-coloring modes (`top +q` / `top -q` / `top |q|`) and layer/head navigation sliders for click-then-scrub inspection |
| v3.7.9  | 2026-04-27 | `samples.npz` schema co-located with `nd.pkl` (copied/sliced on import); unified `display_client.py` with kind-based renderer dispatch; concrete time-series-regression renderer for climate |
| v3.7.8  | 2026-04-27 | MuRS import `--batch-size N` slices into per-batch container `<name>/bNNN/`; loader auto-descends with batch chooser; display clients route by `samples.pkl` trigger keys |
| v3.7.7  | 2026-04-26 | UX polish: slider double-click reset, log-mapped Field Scale, status bar with head hover, viewport maximize/restore on dbl-click |
| v3.7.6  | 2026-04-26 | Charge percentile range filter (per head, log-tail, signed q or \|q\|); `swap` point modifier |
| v3.7.5  | 2026-04-26 | Field selector with link-layers / link-sequence modifiers; client field-dict groundwork |
| v3.7.4  | 2026-04-09 | Point offset mode (`sub_layer0`), synthetic test dataset |
| v3.7.3  | 2026-02-23 | ZMQ thread-safety, client ID fix, first-render fix |
| v3.7.2  | 2026-02-14 | Code modularization, common zoom, bug fixes |
| v3.7.1  | 2026-02-11 | Structured datasets, display clients, improved UX |
| v3.7    | 2026-02-02 | N-dimensional visualization via datatour |
| v3.6.1  | 2026-01-21 | Dynamic heads, auto WSL IP, rendering options |
| v3.6.0  | 2026-01-20 | ZMQ client-server architecture |

---

## [v3.8.0] - 2026-12-16

**Native everywhere — WSL removed.** Open3D 0.20 renders offscreen natively on Windows, so render heads now run
as local processes on every OS, from the one `.venv`.

Also includes the **v3.7.16 modular layout** (branch `refactor/modular-layout`, see below), merged on top of the
3.8.0 work: every 3.8.0 change to `mndv.py` / `mndv_cli.py` was ported method-by-method into `mndv_host/`,
`mndv_render/` (the new `ExamplesDialog` lives in `mndv_host/dialogs.py`), and checked source-identical with main.
`tests/e2e_heads.py` now spawns native heads, replays 10 window resizes (RESIZE → renderer recreate) before the
point query, and builds its n-head dataset directly (Generate Examples is 1-head now).

### Changed
- Upgraded to **Open3D 0.20** (colleague's patch `mndv-open3d-0.20-macos.patch`):
  - macOS: render heads / `mndv_check.py --render` failed with "EGL Headless is not supported on this platform"
    (0.19's `OffscreenRenderer` forced EGL headless, Linux-only); 0.20 renders via Metal. `install.sh` runs
    `brew install libusb` on macOS (the 0.20 wheel links Homebrew's libusb).
  - Linux: 0.20 renders headless via Vulkan (the EGL path is gone); `install.sh` apt-installs
    `libusb-1.0-0 libvulkan1 mesa-vulkan-drivers` (libusb: the Linux wheel links it too).
  - Perspective camera used `near = -1e6`, `far = 1e6` (invalid; Filament silently fell back, 0.20 raises).
    Perspective now uses `near/far = distance · 1e-3 / 1e3`; ortho keeps the wide range.
- **Windows render heads run natively** (`sys.executable mndv_cli.py`, one process per head), no WSL:
  removed `mndv_cli_starter.sh`, `.venv-wsl`, WSL IP detection (`get_wsl_host_ip`) and path translation
  (`to_wsl_path`). Heads register in ~4 s (was ~11 s via WSL).
- `install.bat`: 2 steps (uv, `uv sync` + `mndv_check.py --host --render`); `install.sh`: macOS + Linux only.
- ZMQ host binds `127.0.0.1` instead of all interfaces (all clients are local now).
- `mndv_check.py`: runs the render check before importing PyQt6 — on Windows Open3D 0.20 fails to load
  ("DLL initialization routine failed") in a process that already imported PyQt6. Heads never import Qt.
- **Black-frame flicker — temporary workaround** (Windows, Open3D 0.20 / Vulkan): `render_to_image()`
  intermittently returns an all-zero image (not even the background), depending on wall-clock time since the previous
  render (idle >~300 ms, sooner after a geometry change; busy CPU makes it worse) and scene size (1M points).
  Reported upstream: https://github.com/isl-org/Open3D/issues/7646 (plain-Open3D repro). `mndv_cli._render_image`
  re-renders up to 7 times, then shows the last valid image; the point-picking ID map returns "no point" instead
  (a zero image would decode as point 0). Counters `_dropped_frames` / `_failed_frames`; warning logged on fallback.
  Measured: usually 1 retry; with 1M points + field arrows up to 16, so ~25% of those switches show the previous frame.
  **Decision: stay on 0.20.** In real 16-head sessions ~1-5% of renders drop and all recover in <=3 retries
  (`profiling/dropped_frames_report.json`), so it is not critical for operation; remove the workaround once #7646 is fixed.
- **In-place point updates**: when the point count is unchanged (frame switch, colour mode, parallax), the head
  rewrites the GPU vertex buffers via `scene.update_geometry` instead of remove + add (`self.cloud` is now an
  `o3d.t.geometry.PointCloud`, float32). Frame switch + render at 1M points: 138 → 55 ms. Mask/subset changes
  (different count) still re-add. Filament uploads from our arrays without copying, so they are kept alive until
  the next render (`_pending_uploads`), otherwise the head crashes.
- **Heads died after ~8 resizes** (Open3D 0.20 / Vulkan): each live `OffscreenRenderer` holds 4 of Filament's 32
  per-process GPU timer queries; resize stashed old renderers (`renderers_old`, because deleting crashed older
  Open3D), so the 9th renderer aborted the head ("More than 32 timers are not supported." in `logs/client_N.out`),
  freezing its viewport and missing QUIT. Resize now frees the old renderer (`clear_geometry` + drop + `gc.collect`);
  safe on 0.20 (30 create/delete cycles; 16 concurrent heads × 20 resizes, all frames good). The stash lines are
  kept commented out in `_initialize_renderer` for a possible return to 0.19.
- **Post-processing removed from the UI (always off); Antialiasing on by default** (View tab; profiler mirrors it).
  PP's tone mapping keeps white below 255 and its dithering adds ~230 grey levels of frame-varying noise, i.e. it
  alters the data colours; the points are unlit, so its lighting effects have nothing to act on. The controls that
  only work with PP (Temporal AA, Ambient Occlusion, SSCT) were removed too, and so were Shadows + shadow type (the
  points are unlit: PCF/VSM shadows give pixel-identical images); the host sends them all as false, the head still
  accepts the fields. Measured on 0.20 at MSAA x8: with PP off, MSAA edge coverage applies only with AA on (9 grey
  levels vs 2 without); FXAA and Temporal AA change nothing (identical images). Checkbox renamed "Antialiasing".
  View tab's Rendering group is now just MSAA + Antialiasing.
- **Stereo parallax default −0.017** when a 1-head dataset is loaded as stereo (double-click resets to it); the
  slider is set to 0 and disabled otherwise (it was 0 everywhere).
- **Field scale range ×10 on both ends**: log slider now 3.16e-5 .. 631x (was 3.16e-4 .. 63x), default still 1x.
- Window title, control-panel header and host/head startup logs show `v3.8` from one constant (`mndv_constants.APP_VERSION`, keep in sync with `pyproject.toml`); they were hardcoded to v3.7.
- Data tab: **"Loaded dataset"** box (wrapped, selectable) with the dataset path under `datasets/`, heads (+ stereo),
  points, dims, and the frames set (`frames_NNNNN`: rot × steps = frames); full path in the tooltip.
- **Generate Examples opens a chooser dialog**: one checkbox per example family with the datasets it creates,
  already-generated ones struck through, and a rough time estimate. Synthetic shapes are on by default; MNIST
  (UMAP / 4×4 pixels) and the neural-network embeddings (`generate_datasets.py`: MNIST + Fashion-MNIST ×
  PCA/UMAP/FCN/CNN, run in the background, separate envs created on first use, takes a while) are opt-in.
  Before, the button always built MNIST too (download + UMAP, about a minute).
- **Examples no longer follow the Data tab's Dims / Heads**: always 1 head; every shape is built at 3D, 4D, 5D
  plus the dialog's **Extra dimension** (default 10), which also sets the MNIST-UMAP and NN embedding dimension
  (synthetic set: under a minute). Cube above 5D is built locally (datatour stops at 5D), capped at 10D.
  `generate_example_datasets(datasets_dir, extra_dim, ..., examples=[...])`.
- `generate_datasets.py --dims N`: override every model's embedding dimension (keys/weights renamed, `fcn10` → `fcnN`).
- **UMAP moved out of the main env** into its own uv env `envs/umap` (like `envs/torch`; created on first use,
  ~350 MB) via `umap_env.run_umap()`; used by the MNIST UMAP example and `umap` models in `generate_datasets.py`.
  Main env: 1.1 GB → ~0.9 GB (umap-learn, numba, llvmlite, pynndescent gone; tqdm kept).
- Display tab is scrollable (vertical scrollbar when the controls don't fit), like the Filter tab's label list.
- `hard_exit()` (`mndv_cli_utils`) for the check, heads and profiler: skips interpreter teardown (Open3D
  renderer destructor) and keeps the real exit code on Windows (Open3D 0.20 turned `os._exit(0)` into 127).

### Fixed
- **Stereo parallax on field arrows**: arrow tips were shifted by the depth of their base point, not their own, so
  arrows were drawn with the wrong stereo disparity (error `eye·parallax·f_z·field_scale`, growing with Field Scale).
  Tips now get the shift for their rendered depth `z + f_z·field_scale` (verified to float32 precision for both eyes,
  field scale 1e-3 .. 50).

### Performance (`profiling/render_profile.json`, RTX 5090, 960x540, mean of 1000)
| Setup | render 1e4 / 1e5 / 1e6 pts | switch+render 1e6 |
|-------|----------------------------|-------------------|
| 0.19, WSL, OpenGL via Mesa d3d12 (v3.7.15) | 21 / 22 / 22 ms | 158 ms |
| 0.20, WSL, Vulkan → llvmpipe (software) | 19 / 31 / 161 ms | 266 ms |
| **0.20, native Windows** | **11 / 11 / 12 ms** | **115 ms** |

### Changed (naming)
- The project is **mNDV — Multi-space Native-Dimensional Visualizer** (was "NDV Display" / "Multi-head …"):
  README, window title, logs, docs and docstrings. "Head" stays the term for one representation space /
  viewport in the code, UI and docs; module and file names are unchanged.

### Added
- **CVAE experiment** (`cvae10` in `datasets_config.yml`, off by default; `generate_datasets.py --models cvae10`):
  conditional VAE over an image + `[label, p_true]` class token, mixed by self-attention over 49 CNN image
  tokens; decodes the clean image with per-pixel std and the correct class with per-class score std. Inputs are
  corrupted at training time (rotation/shift/noise/erasing; label randomised with prob `1 − p_true`). Exported
  as one head with each sample at `p_true` 0 / 0.5 / 1 (`layer_idx` 0/1/2), labels true / predicted / correct
  class, charges `z_std` / `pix_std` / `cls_std` / `p_pred` / `p_label` (mean output probabilities).
  See `docs/datasets.md`.
- Frames: static colour modes are shared by all frames instead of deep-copied into each (pickle stores them
  once): 30k-point CVAE frames 26 GB → 3.2 GB; same format, existing datasets load unchanged.
- `generate_datasets.py --models KEY[,KEY]`: run only the listed models, regardless of `enabled`.
- Host startup: `mndv.py --help` / bad arguments no longer crash with `NameError`; a failing `MainWindow`
  logs and exits instead of leaving a windowless `app.exec()` running.
- `profiling/dropped_frames_report.json`: dropped-frame stats from real 16-head sessions (per head: renders,
  recovered drops, retry histogram, fallbacks). 2026-12-11: 1.05% (run with resizes) to ~4.6% (autoplay run) of
  renders dropped, all recovered in <=3 retries, none reached the host.
- `profiling/profile_render.py`: render-head benchmark (static render; frame switch + render; optional field),
  1000 runs per point count, appends system/GPU/graphics-path/git info + timing stats to
  `profiling/render_profile.json`; `--report` compares records. Docs: `docs/profiling.md`.
  Baseline (Threadripper 9970X, RTX 5090 via WSL Mesa d3d12, 960x540): render ~22 ms flat for 1e4-1e6 points;
  switch+render 22 / 30 / 158 ms at 1e4 / 1e5 / 1e6.

---

## [v3.7.16] - 2026-12-09

### Changed (no behaviour change)
- **Host** `mndv.py` (2470 → ~300 lines): `MainWindow` is now composed of mixins in `mndv_host/`
  (`clients`, `filters`, `panel`, `controls`, `data_io`) plus `dialogs`, `viewport`, `common`.
- **Display client** `display_client.py` (1681 → ~360): renderers moved to `mndv_display/`, one file per kind.
  Renderer modules log through the `mndv_display` package logger (same log file as before).
- **Render head** `mndv_cli.py` (1199 → ~800): ZMQ command handlers → `mndv_render/commands.py`,
  point picking → `mndv_render/picking.py`.
- Verified as a pure move: every method's source is identical before/after (scripted check over all 12 classes).
  Repo-root path lookups (`__file__`) in moved code were adapted to the new depth.

### Added
- `tests/test_smoke.py` (pytest, dev dependency group): imports, mixin method-shadowing guard, kind → renderer
  routing, every render-head command registered **and** documented in `docs/zmq_protocol.md`, example dataset build/load.
- `tests/e2e_heads.py`: offscreen host → real render heads (WSL on Windows, native elsewhere) → images + point query.
  Passing on Windows+WSL (2 heads, stereo) and with native heads inside WSL.
- CLAUDE.md: Code Map (which file a change goes in), verify commands, git-worktree workflow for isolated tasks.

---

## [v3.7.15] - 2026-12-09

### Added
- **`install.bat`** (Windows): installs uv, builds the host env in `.venv`, then runs `install.sh` inside WSL
  for the render-head env `.venv-wsl`. Detects a missing WSL distro and prints the `wsl --install` steps.
- **`install.sh`** (macOS / Linux / WSL): installs uv, apt-installs missing OpenGL/EGL/Mesa (+ Qt xcb) libs,
  `uv sync`, self-check.
- **`mndv_check.py`**: `--host` (imports) / `--render` (Open3D offscreen render of a tiny cloud) self-check.
- **`mndv.bat` / `mndv.sh`** launchers (`uv run python mndv.py`); `m.bat` / `m.sh` kept as aliases.
  Legacy `user_conda_path.*` still honoured when no `.venv` exists.
- `.python-version` (3.12); `.gitattributes` keeps `*.bat` CRLF.

### Changed
- `pyproject.toml`: full dependency list (adds pyyaml, datatour, matplotlib, scipy, scikit-learn, umap-learn,
  pillow), `requires-python <3.13` (Open3D), `python-preference = "only-managed"` (conda Python broke PyQt6 DLLs),
  readme name fixed (`readme.md`). `uv.lock` is now part of the repo.
- WSL render heads use `.venv-wsl` (was `.venv`, which now belongs to Windows); `mndv_cli_starter.sh` runs
  `.venv-wsl/bin/python` directly (no per-head `uv run`) and is WSL-only.
- README: Installation section per OS, link to the Medium article; `docs/env_setup.md` rewritten with troubleshooting.

- **Torch env for FCN/CNN dataset generation** is now a separate uv project `envs/torch/` (Python 3.14, own `.venv`,
  CUDA 12.8 torch on Windows/Linux — RTX 50xx capable — PyPI/MPS on macOS), created on first use;
  `generate_datasets.py` calls `uv run --project envs/torch`. `run_torch.bat` (conda `mursvis_3.14`, hardcoded path,
  Windows-only) removed. `generate_datasets_torch.py` picks cuda → mps → cpu.

### Fixed
- macOS / Linux: head spawn always went through `wsl bash …` with the Windows-only `CREATE_NEW_PROCESS_GROUP`;
  now heads run natively (`sys.executable mndv_cli.py --host 127.0.0.1`, `start_new_session`).
- Linux: `get_wsl_host_ip()` raised `FileNotFoundError` (no `ipconfig`), uncaught in `ZMQHostThread`; now
  Windows-only and raises `RuntimeError`. IPv4 line match is locale-tolerant.
- Child processes no longer write to the host terminal: render heads / display clients log to file only, and the host
  redirects each child's raw stdout+stderr to `logs/client_<id>.out` / `logs/display_<name>.out` (was an unread PIPE
  that could block a chatty head). Uncaught host exceptions and a cancelled frame dialog are now logged to `host.log`.
- WSL path of the repo comes from `wslpath` (`to_wsl_path`) instead of string munging (custom automount roots).

## [v3.7.14] - 2026-06-12

### Added
- **Stereo parallax — view a single-head dataset as a 2-viewport stereo pair.**
  - **Trigger:** `DatasetDialog` ("Select Frame Configuration") gains a
    *Load as stereo (1→2 heads, depth parallax)* checkbox, enabled only when the
    dataset has 1 head.
  - **Two views:** when on, the host spawns 2 render clients/viewports both bound
    to data-head 0, with eyes `-1` (left) / `+1` (right). Implemented via a
    display-vs-data head mapping (`head_source` / `head_eye`) so frame routing and
    per-head point masks resolve both views to head 0.
  - **Parallax (client-side, live):** each view shifts the projected x by depth,
    `x' = x + eye·scale·(z − z0)`, with `z` = projected depth and `z0 = 0`
    (convergence at origin; parameterized for later exposure). Applied in
    `mndv_cli.py :: set_points` before the field LineSet is built, so arrows stay
    attached to their (shifted) base points.
  - **Slider:** a `Parallax` `SliderWidget` on the Display tab (range −0.1..+0.1,
    default 0, double-click resets), enabled only in stereo mode; broadcasts the
    shared scale. New ZMQ commands `SET_PARALLAX {scale}` and
    `SET_PARALLAX_EYE {eye}`; both synced to (re)connecting clients.
- Example datasets reverted to **identical heads** (no per-head data offset); the
  two stereo views are now a pure display-time effect.

---

## [v3.7.13] - 2026-06-11

### Added
- **"Generate Examples" button** (Data tab) + new module `example_datasets.py`.
  Given the tab's **Dims (N)** and **Heads (H)** fields, it builds the canonical
  shapes from `datatour.dtutils.examples` into datasets named
  `datasets/<shape>_<N>D_<H>H/`. Each example carries:
  - **Layers** — the shape scaled by `[0.7, 0.8, 0.9, 1.0]`, flattened in
    `(layer, sample)` order with `layer_idx` / `sample_idx` labels.
  - **Charge `r`** — Euclidean distance from origin, per point (first charge, so
    the Filter tab's per-head charge percentile operates on it).
  - **Field `v`** — the displacement rotating each point ~10° about the origin in
    the (0, 1) plane.
  - All heads carry identical data (no per-head transformation baked in); stereo
    views are a display-time feature (1->2-head parallax).
  - Fixed-dim shapes (`cube` 5D, `table` 4D) are always built; parametric shapes
    (`ball_shell`, `sphere_equators`, `filled_cube`, `filled_sphere`) use N.
    `sphere_equators` is capped at 5D (it enumerates ~n!/2 equator circles).
    Existing dataset dirs are skipped.
- **One-vs-rest color cap `MAX_OVR_CLASSES = 32`** (`mndv_data.py ::
  generate_all_colors`) — `{label}_ovr_{class}` modes are now generated only for
  low-cardinality labels. A near-unique per-point label (e.g. the example
  datasets' `sample_idx` with hundreds of distinct values) previously emitted one
  full `(n_samples, 3)` array per class, each copied into every projected frame —
  exploding the frames pickle into tens of GB and hanging `save_frames`. The
  single `{label}_ord` gradient mode is still emitted for any cardinality. Fixes
  the "Generate Examples" hang on `sphere_equators` (494 MB instead of 11 GB).
- **`build_frames(rot_seed=...)`** (`mndv_data.py`) — when set, re-seeds numpy to
  a fixed value before each head's projection so **every head shares the identical
  rotation sequence** (heads become frame-by-frame comparable; only the field
  differs). The rotation-matrix cache is pre-warmed first so matrix *generation*
  never consumes the global RNG asymmetrically across heads. Default `None` keeps
  the original independent-per-head behavior. The example generator passes a
  shared seed; verified that all heads produce byte-identical frame `xyz`.

---

## [v3.7.12] - 2026-05-04

### Added
- **Field modifier `force_max1`** — new entry in the Field selector
  that renders the stored `'force'` field divided by its per-head
  maximum norm (so the longest vector is unit length, all others
  preserve their relative magnitude). Computed in `mndv_cli.py ::
  set_points` alongside `link_layers` / `link_sequence`. The stored
  field's third component is the complementary-depth norm `uvz`, so
  `|[u, v, uvz]|` equals the full Nd norm and is invariant under
  datatour rotation — the same scale factor falls out of every frame
  and no cross-frame caching is needed. Each head client computes its
  own factor independently. The Field Scale slider sits on top
  unchanged: pick `force_max1`, then dial the slider to taste.

---

## [v3.7.11] - 2026-05-04

### Added
- **`TimeSeriesRegressionRenderer` charge curve & head strip** (also
  used by `sequence_prediction` / peaks). The figure now appends two
  optional subplots below the per-channel series:
  - **Charge curve** — `q[head_slider, layer_slider, sample, t]` vs
    `t`, with a vline at the clicked seq_pos. Always shown when
    `nd.pkl` carries charges; degrades silently if not.
  - **Head-activity strip** — for each `t`, the head with the most
    extreme rank at the clicked layer is colored via
    `gen_color_16_colors`. Mode picker (`Heads: top +q / top -q /
    top |q|`) chooses the rank criterion; `Heads: none` hides it.
- **Layer / head sliders** in the time-series panel — same shape as
  the text renderer. Click → snap to clicked `(layer, head)`; drag to
  scrub.

### Changed
- **`BaseRenderer` now owns the rank-cache helpers**:
  `_ensure_layer_ranks`, `_heads_per_seq_pos`, `_charges_per_seq_pos`,
  `_configure_slider`, `_set_slider_silent`, plus the per-instance
  `_L` / `_H` / `_rank_cache` / `_layer_indices_cache` state.
  `BaseRenderer.attach` discovers `_L` / `_H` and clears caches before
  calling `_on_loaded`. `TextClassificationRenderer` now consumes
  these helpers from the base instead of duplicating them.

---

## [v3.7.10] - 2026-05-01

### Added
- **Head-coloring modes for `TextClassificationRenderer`.** Three new
  entries in the Color combo color each token by the *head* in which
  this token's charge has the most extreme rank within the clicked
  layer:
  - `Head: top +q` — head where charge is most positive (rank 0 = max)
  - `Head: top -q` — head where charge is most negative
  - `Head: top |q|` — head where `|q|` is largest

  Head→color mapping uses `mndv_data.gen_color_16_colors`. Per-token
  tooltips show `head=<h>  rank=<k>`. Status bar shows the picked-head
  histogram.
- **Layer / head navigation sliders** below the color controls. After a
  click the sliders snap to the clicked `(layer_idx, head)` and let the
  user scrub through other slices without re-clicking. The layer slider
  invalidates the rank cache for the new layer; the head slider only
  affects the Q-heatmap mode (head-coloring picks heads itself).
- Per-(layer, mode) rank cache so layer scrubbing only recomputes
  ranks the first time each layer is visited.

---

## [v3.7.9] - 2026-04-27

### Added
- **Auto-promote classification targets into `nd.pkl` labels.** When
  importing MuRS data with `--import-murs`, if the co-located
  `samples.npz` has `sample_display_kind` in `{text_classification,
  tabular_classification}`, two extra integer label arrays are added to
  the `nd.pkl` `labels` dict: `target` (encoded
  `sample_display_target_label`) and `prediction` (encoded
  `sample_display_prediction_label`), both indexed over
  `sample_display_label_names`. The existing color-mode generator turns
  them into `y_target_ord` / `y_target_ovr_<i>` / `y_prediction_ord` /
  `y_prediction_ovr_<i>` modes — no UI change needed. Strings absent from
  the vocab map to `-1`. New helper:
  `mndv_data.read_classification_targets`.
- **`TextClassificationRenderer`** for IMDB / amazon_polarity. Renders
  the decoded sentence as token chips with the clicked token outlined.
  Optional charge heatmap colors each token by the per-head charge of
  the point at `(sample_idx, layer_idx, seq_pos=t)` for the clicked
  head — divergent `RdBu_r` on signed `q`, sequential `Reds` on `|q|`
  (toggle matches the host's percentile filter convention). The display
  dispatcher now co-loads `nd.pkl` next to `samples.npz` so any
  renderer can reach per-point charges; `BaseRenderer` exposes
  `_charges_for_head` and `_label_array` helpers.
- **`--max-batches N` cap for batch-split imports** — limits the total
  number of `bNNN` chunks written. Requires `--batch-size`. Useful when
  conversion is slow or disk is tight; later chunks are simply skipped.
- **`samples.npz` schema co-located with `nd.pkl`** — `convert_murs_to_mndv`
  now copies (or slices, in batch-split mode) the source `samples.npz`
  alongside the generated `nd.pkl`. Slicing rule: any per-sample array
  (leading dim equal to `sample_display_sample_idx.shape[0]`) is sliced
  `[start:end]`; shared / metadata arrays are copied as-is. Helper:
  `mndv_data.write_samples_chunk`. Schema reference (read-only):
  `external/sample_display.py`.
- **Unified `display_client.py`** — single PyQt6 process, kind-based
  dispatch. On `LOAD_SAMPLES` it loads the `.npz`, reads
  `sample_display_kind`, looks up the renderer in
  `mndv_constants.KIND_RENDERERS`, and swaps a `QStackedWidget` to the
  matching panel. Concrete renderers: `text_classification` (token chips
  + charge heatmap), `tabular_classification` (per-feature histogram
  grid with the clicked sample's value vlined and the clicked feature's
  subplot outlined), `time_series_regression` (3-channel plot with vline
  band on the clicked seq position — climate-style; reused by
  `sequence_prediction` since the schemas match), `generic` (label dump).
- **`TabularClassificationRenderer`** for diabetes. Each cloud point
  maps to a `(sample, feature)` pair via `seq_pos = feature_idx`; the
  panel pre-bins per-feature histograms once on load, then on click
  draws a red vline at the sample's value on every subplot and outlines
  the clicked feature's subplot in yellow. A value table below the grid
  highlights the clicked feature row.
- **`display_client.py` spawn** — `mndv.py` spawn resolution now tries
  `{name}_display_client.py` then `{name}.py`, so the unified client
  can be listed in `mndv_config.yml` as `display_client`.
- `mndv_data.peek_samples_kind(ds_dir)` — reads `sample_display_kind`
  from `samples.npz`; returns `None` for missing/malformed (no crash).

### Changed
- **`LOAD_SAMPLES` no longer carries a `kind` field** — the file is the
  single source of truth; the display reads `sample_display_kind` itself.
  Host stays out of the schema. The `available_keys` field added in
  v3.7.8 is also gone.
- `mndv_constants`: replaced `DISPLAY_TRIGGER_KEYS` (key-set routing)
  with `KIND_RENDERERS` (kind → renderer class name). Added
  `SAMPLE_DISPLAY_SCHEMA_VERSION = 1`.
- `mndv_config.yml`: `displays.clients` now defaults to
  `[display_client]`; legacy `image` left commented as a template.
- `image_display_client.py` is deprecated (kept as a single-purpose
  template; no longer spawned by default).

### Migration
- Re-import datasets from MuRS with `generate_datasets.py --import-murs`
  to pick up the co-located `samples.npz`.
- Old datasets that only have `samples.pkl` keep loading; they just
  don't reach the unified display (the legacy `image_display_client.py`
  can be re-enabled in config if needed).

---

## [v3.7.8] - 2026-04-27

### Added
- **MuRS batch-split imports** — `generate_datasets.py --import-murs --batch-size N`
  slices the source NPZ along its `B` (batch) dimension into independent MNDV
  sub-datasets:
  ```
  datasets/<name>/        # batch container — no nd.pkl at this level
    b000/                 # complete MNDV dataset (samples 0..N-1)
      nd.pkl
      ...
    b001/                 # samples N..2N-1
      ...
  ```
  Mutually exclusive with `--batch-start` / `--n-batch-samples`. `--force`
  wipes the entire container before re-importing.
- **Loader auto-descent** — selecting a batch container in the **Load** dialog
  opens a small `BatchChoiceDialog` listing the `bNNN` sub-datasets; picking
  one descends into it. Flat datasets (with top-level `nd.pkl`) keep working
  unchanged. Detection is structural — no metadata needed.
- **`mndv_data` helpers** — `is_batch_container(dir)` and
  `list_batches(dir)` (sorted `b\d{3,}/` children that contain `nd.pkl`).

### Changed
- `convert_murs_to_mndv` now takes `tgt_dir` as a parameter; container
  existence / `--force` semantics moved to the caller.
- **Display routing by `samples.pkl` trigger keys** — host now peeks
  `samples.pkl` top-level keys at dataset load time and stamps the
  `LOAD_SAMPLES` broadcast with `available_keys`. Each display client owns a
  `TRIGGER_KEYS` set (e.g. `image_display_client.py: {'images'}`) and no-ops
  when there's no overlap. Registry of expected display→keys mappings lives
  in `mndv_constants.DISPLAY_TRIGGER_KEYS`. Backwards-compat: if the host
  doesn't send `available_keys`, the client processes (legacy behavior).
  See `tasks/todo_display_types_spec.md` §6.

---

## [v3.7.7] - 2026-04-26

### Added
- **Slider double-click reset** — every `SliderWidget` now resets to its
  `slider_default` on double-click of the slider track/handle. Backed by a tiny
  `DoubleClickResetSlider` subclass so the behavior is uniform across all sliders
  with no per-call wiring.
- **Log-mapped Field Scale** — `FIELD_SCALE_SLIDER` switched to a log10 mapping
  symmetric around `1.00x`. New range ≈ `3.16e-4x … 63x` (~5.3 decades; ±~3.5/+1.8
  dex from neutral), default `1.00x`. `SliderConfig.log_scale` flag drives a
  `display = 10**(slider_value / divisor)` mapping inside `SliderWidget`.
- **Status bar** — main window now exposes `statusBar()`. Default message reflects
  startup state.
- **Head hover identification** — moving the cursor over a viewport shows
  `Head N / total  (head_renderer-NNNN)` in the status bar; leaving restores the
  default. `ViewportWidget.hover_entered` / `hover_left` signals are wired in
  `_rebuild_viewport_grid`.
- **Viewport maximize/restore on double-click** — left double-click on any head's
  viewport expands it to span the entire grid (siblings hidden, widget raised);
  a second double-click on the same viewport restores the original grid position
  and re-shows siblings. Original `(row, col, rspan, cspan)` is captured before
  maximizing via `QGridLayout.getItemPosition`. Camera state and aspect ratio are
  untouched — only the widget's grid cell changes. Resets automatically when the
  viewport grid is rebuilt (e.g. head count change).

---

## [v3.7.6] - 2026-04-26

### Added
- **Charge percentile range filter** — new "Charge percentile (per head)" group at the
  top of the Filter tab. Two sliders (`From`/`To`) select a quantile range over each
  head's charge distribution; points outside the range are masked out. Composes (AND)
  with the existing label filter.
  - **Per-head independence** — quantile bounds are computed from each head's own
    distribution, so the cut is invariant to absolute charge magnitudes.
  - **Log-tail axis** — slider position `s ∈ [-80, +80]` maps to quantile `q` on a
    smooth log-tail axis: at `s = -80` → `10⁻⁸`, at `s = 0` → `0.5`, at `s = +80`
    → `1 − 10⁻⁸`. `log10(q)` interpolates linearly from `log10(0.5)` to `-8` on the
    low half and `log10(1−q)` does the same on the high half — so resolution is
    fine in the tails and smooth through the median (no seam jump at `s = 0`).
  - **`|q|` toggle** — "Range over |q|" checkbox switches the percentile reference
    from signed `q` to magnitude `|q|`, so the range selects on absolute value tails
    (useful when sign is symmetric and the interesting cut is on magnitude).
  - **Handle swap** — dragging the lower handle past the upper one (or vice versa)
    swaps their values: the dragged value becomes the new opposite bound. No clamping,
    no dead zones.
  - **Per-head SET_POINT_MASK** — mask pipeline refactored from broadcast to per-head
    `send_command(head_idx, …)`; `_compute_point_mask(head_idx)` ANDs the global label
    mask with the per-head charge mask. `_sync_all_settings_to_client` now sends the
    per-head mask so late joiners get the right cut.
  - **Reset wiring** — group-local "Reset" button restores `[0, 100]%`; `Show All` and
    dataset load both reset percentile (and `|q|` mode) along with label filters.

### Changed
- Refactored `_compute_point_mask` into `_compute_label_visible_mask` (global) and
  `_compute_charge_visible_mask(head_idx)` (per head) for separation of concerns.

### Added (point modifier)
- **`swap` point modifier** — new option in the Modifier selector. Renders the stored
  `'force'` field as point positions and the original positions as the arrows (literal
  coords ↔ field swap), useful for "where does the force point to" visual inspection.
  Bypasses the Field selector in this mode — the original xyz is the active arrows.

---

## [v3.7.5] - 2026-04-26

### Changed
- **Renamed** `SET_POINT_OFFSET` → `SET_POINT_MODIFIER` (and `point_offset_mode` →
  `point_modifier_mode`, UI label "Offset:" → "Modifier:") — symmetric with the new
  `SET_FIELD_MODIFIER`. Mode values unchanged (`'none'`, `'sub_layer0'`).

### Added
- **Field selector** — new "Field:" dropdown in the Vector Field panel choosing which
  named vector field is rendered. Options:
  - `force` — the stored model output field (default)
  - `link_layers` — computed at render time as `R[l+1] − R[l]` per point (displacement
    to the layer-(l+1) counterpart). Makes layer-to-layer movement of representations
    directly visible. Last layer maps to itself (zero vector).
  - `link_sequence` — computed at render time as `R[s+1] − R[s]` per point (displacement
    to the seq-position-(s+1) counterpart, within the same layer & sample). Makes
    sequence-axis structure directly visible. Last seq position maps to itself (zero).
  - Client builds `_next_layer_map` (from `layer_idx`) and `_next_seq_map` (from
    `seq_pos`) index arrays on frame load, using the same per-key mask convention as
    `_layer0_map` (no axis-order assumption).
  - Computed at render time from raw positions; orthogonal to point offset
    (`sub_layer0` composes correctly with link fields — displacement vectors are
    invariant under the layer-0 subtraction).
  - Use the existing "Show Field" checkbox to toggle visibility — selector picks WHICH field.
  - New ZMQ command `SET_FIELD_MODIFIER {mode}` (mode = field key) synced to all clients
    including late joiners.
- **Client-side named-field dict** — `set_points()` now accepts `field` as either an
  `Nx3` ndarray (auto-wrapped as `{'force': arr}`) or a `dict[str, ndarray]`. Internal
  selection by modifier mode; falls back to first available field if requested key is
  missing. Forward-compatible: a future ds-generation iteration can route named field
  dicts through the pipeline (and the dropdown can be populated from dict keys) without
  client refactor.

---

## [v3.7.4] - 2026-04-09

### Added
- **Point offset mode** — new "Offset:" dropdown in the Point Cloud panel (`none` / `sub_layer0`).
  When `sub_layer0` is active, each point's layer-0 counterpart position is subtracted at render
  time, centering the view on per-token drift from the first transformer layer rather than
  absolute embedding positions.
  - Client builds a `_layer0_map` index array on frame load by reading `layer_idx` from
    `nd.pkl`; mapping is label-driven (per-layer mask, no axis-order assumption).
  - Offset applied on full point array before point-mask subsetting.
  - New ZMQ command `SET_POINT_OFFSET {mode}` synced to all clients including late joiners.
- **Synthetic test dataset** — `generate_datasets.py --generate-test-vectors` creates
  `datasets/test_vectors/`: unit-sphere points across L layers with sequential-connection
  field vectors (known length) and a per-layer shift for validating `sub_layer0`.

---

## [v3.7.3] - 2026-02-23

### Fixed
- **ZMQ thread-safety** — all socket operations go through a `queue.Queue`; `send_command`/`send_to_all` only enqueue, `_drain_outgoing` does all sends in the ZMQ thread
- **ZMQ client ID management** — added `_id_to_identity` reverse dict (O(1) lookup); fixed `image_received`/`response_received` signal types to `pyqtSignal(object, ...)`; added explicit `isinstance(client_id, int)` guards in host handlers; display client now sends full `"display-image"` identity as `client_id`
- **Client count denominator** — correctly includes display processes everywhere
- **First-render correctness** — removed premature `_render_all()` from `_load_norm_frames()`; render triggered only after settings sync

### Changed
- **UI defaults** — orthographic projection on by default; sync-scale on by default
- **Machine-local conda path override** — `m.bat`/`m.sh` check for `user_conda_path.bat`/`user_conda_path.sh`

---

## (v3.7.2)

### Added
- Optional common zoom: sync zoom level across all viewports

### Changed
- Extracted shared modules from monolithic files:
  - `mndv_constants.py` — centralized constants and slider configs (replaced scattered magic numbers)
  - `mndv_utils.py` — `ThrottledSender` and `AutoFPSController` utilities
  - `mndv_widgets.py` — reusable `SliderWidget` and `GenericSliderHandler` (simplified repetitive UI)
  - `mndv_cli_utils.py` — `Frame`, `FrameManager`, `DirtyFlagsManager`, `CommandDispatcher` (client-side)
- Unified delayed call patterns (throttled render, auto-FPS) into shared utilities
- Improved logging with UTF-8 encoding

### Fixed
- Display clients spawned before ZMQ server port confirmed — caused connection failures when default port was in use and auto-incremented
- Display client quit bug

---

## (v3.7.1) - 2026-02-11

### Added
- Structured dataset storage with nd.pkl, samples.pkl, frames_info.pkl
- Sample display interface and image display client for point inspection
- Auto-FPS mode for smoother animation rendering
- Multi-instance easy starting

### Changed
- Unified client interfaces (renamed rendering clients to head_renderer)
- Improved logging with traceback support
- Unified sample datasets generation

### Fixed
- Bug fix for data crash when no vectors present

---

## [v3.7] - 2026-02-02

N-dimensional point cloud visualization via datatour projections.

### Added
- Load external Nd scalar + vector pointcloud data
- GrandTour projection approach via datatour library
- Color modes: point_id, random, z_depth, label-based, one-vs-rest
- Normalization modes: center, cube
- Data import interface for third-party data
- Server IP identification without WSL (Mac/Linux support)
- Collaborative guidelines formalized (Mykhailo.md)

### Changed
- Refactored normals to vector field system
- Different line width scaling for orthographic projection (10x wider)
- Replaced prints with logging throughout
- Increased waiting time for clients
- Enforced LF line endings via .gitattributes

### Fixed
- Projection regeneration upon color mode change
- Avoided frame regeneration for same loaded data

### Removed
- Old/test versions cleaned up
- Non-essential normalization modes eliminated

---

## [v3.6.1] - 2026-01-21

Dynamic grid layout and improved UX.

### Added
- Dynamic heads: 0-16 viewports with auto-sized NxM grid
- Auto-detect WSL host IP from ipconfig
- Line width slider (0.05-5.0) for normal vectors
- Point label display for mid-click query results
- Points count spinbox
- Auto-render after client loads frames
- Support for running locally without WSL on Linux/Mac

### Changed
- Replaced spinboxes with text inputs for heads/points
- Renamed "Generate" button to "Test"
- Tidied up UI with render options

### Fixed
- Background color on point ID rendering
- Removed killed clients from ZMQ tracking
- Fixed render defaults
- Send resize and default render options before first render

---

## [v3.6.0] - 2026-01-20

ZMQ-based client-server architecture with multi-viewport rendering.

### Added
- ZMQ ROUTER/DEALER communication between Windows host and WSL clients
- Off-screen rendering clients running in WSL
- Multi-window multi-data visualization (2x2 viewport grid)
- Camera controls: left-drag rotate, wheel zoom
- Render throttling to prevent queue overflow

### Changed
- Decoupled UI (Windows/Qt) from rendering (WSL/Open3D)
- ZMQ queue optimization for render performance

---

## Pre-v3.6 History

### v3.5 - Dead Branch
- Attempted multi-window via multiple Open3D instances
- Abandoned due to Open3D limitations

### v3.4 - Working Dev Reference
- Single Open3D window with PyQt6 controls
- Offscreen rendering captured to Qt widget
- Mouse controls for camera manipulation

### v3.3 and earlier
- Initial visualization implementations
- Performance and stability improvements
- Basic docstrings and readme

### Initial Commit
- Transformer MSU visualization scripts
