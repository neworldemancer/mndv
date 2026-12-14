# Render Profiling

`profiling/profile_render.py` measures render-head performance and appends one JSON record per run to
`profiling/render_profile.json` (kept in git — the permanent history used to compare implementations/machines).

```bash
uv run python profiling/profile_render.py --label baseline
uv run python profiling/profile_render.py --label my-change --field
uv run python profiling/profile_render.py --report                # table of all records
```
Same commands on Windows, macOS and Linux (renders in-process, like a head). Options: `--points 1e4,1e5,1e6` (default),
`--runs 1000`, `--warmup 20`, `--size 960x540`, `--field`, `--notes "..."`.

## What is measured

The real `Open3DRenderClient` runs in-process (no sockets), configured with the host's UI defaults through the
same command handlers the host uses (point size 20/15, ortho, MSAA x8 + AA, post-processing off (since v3.8.0 PP is always off; earlier records: AA off, PP on), field off).
Two frames A/B (positions, colours, field) are pregenerated per point count.

| Benchmark | Per iteration |
|-----------|---------------|
| `render` | `render(force=True)` of an unchanged scene |
| `switch_render` | `SET_FRAME_INDEX` toggling A↔B, then `render(force=True)` — point update + render, as in animation |
| `switch_render_field` (`--field`) | same, with the vector field shown (LineSet rebuild) |

Per benchmark: `wall_ms` (around the call) and `render_ms_internal` (the head's own timer, as reported to the host),
each with mean / median / std / p5 / p95 / min / max / fps, plus `blank_frames` (all-zero images returned to the
host — dropped frames; should be 0).

### Known: dropped (all-zero) frames with Open3D 0.20 / Vulkan

Open3D bug, reported as https://github.com/isl-org/Open3D/issues/7646 (Windows / RTX 5090, Dec 2026).
`render_to_image()` sometimes returns all zeros (not even the background). It depends on the wall-clock time since
the previous render (1M points, unchanged scene: 0% at <=100 ms, ~90% after 1 s; sooner after a geometry change;
busy CPU makes it worse); 10k points were not affected. `mndv_cli._render_image` re-renders up to 7 times, then
returns the last valid image. `blank_frames` counts zero images that still reached the host (0 with the fallback;
records before v3.8.0's fallback could show some, e.g. #4 with field arrows at 1M).

Real-session counts live in `profiling/dropped_frames_report.json` (per run: per-head renders, recovered drops,
retry histogram, fallbacks). 2026-12-11, 16 heads: ~1-4.6% of renders dropped, all recovered within 3 retries, no
fallback, no black frame reached the host. Add a run there by hand after notable sessions.
