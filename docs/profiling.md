# Render Profiling

`profiling/profile_render.py` measures render-head performance and appends one JSON record per run to
`profiling/render_profile.json` (kept in git — the permanent history used to compare implementations/machines).

```bash
uv run python profiling/profile_render.py --label baseline        # Windows: re-runs itself inside WSL (.venv-wsl)
uv run python profiling/profile_render.py --label my-change --field
uv run python profiling/profile_render.py --report                # table of all records
```
macOS / Linux: same commands (heads render natively). Options: `--points 1e4,1e5,1e6` (default),
`--runs 1000`, `--warmup 20`, `--size 960x540`, `--field`, `--notes "..."`.

## What is measured

The real `Open3DRenderClient` runs in-process (no sockets), configured with the host's UI defaults through the
same command handlers the host uses (point size 20/15, ortho, MSAA x8, post-processing on, field off).
Two frames A/B (positions, colours, field) are pregenerated per point count.

| Benchmark | Per iteration |
|-----------|---------------|
| `render` | `render(force=True)` of an unchanged scene |
| `switch_render` | `SET_FRAME_INDEX` toggling A↔B, then `render(force=True)` — point update + render, as in animation |
| `switch_render_field` (`--field`) | same, with the vector field shown (LineSet rebuild) |

Per benchmark: `wall_ms` (around the call) and `render_ms_internal` (the head's own timer, as reported to the host),
each with mean / median / std / p5 / p95 / min / max / fps.

## Record contents

`label`, `notes`, `timestamp`; `git` (commit, branch, subject, `dirty` + `diff_sha1` of uncommitted changes);
`system` (OS, CPU name / physical+logical cores / clock, RAM, GPU + driver, WSL flag, `windows_host` CPU/GPU/RAM
when run via WSL, anonymised `machine_id` = hash of hostname); `graphics` (API — Open3D's Filament uses OpenGL;
context, e.g. EGL headless; driver path, e.g. Mesa d3d12 under WSL; GL renderer string when `eglinfo` is present;
Open3D init log); `settings` (size, runs, the exact command dicts); `results` per point count.

## Comparing a patch

1. Run with `--label baseline` on the current commit.
2. Apply the patch, run again with a new label (uncommitted changes are fingerprinted in `git.diff_sha1`).
3. `--report`; compare rows with the same `machine` and point count. Keep other GPU load (games, video) off.
