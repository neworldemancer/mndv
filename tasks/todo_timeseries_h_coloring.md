# Time-Series Renderer — Head Coloring + Charge Curve + Layer/Head Navigation

**Status**: Open (in progress)
**Priority**: medium — extends the climate / peaks panel with the same
inspection power the text renderer just got
**Touches**: `mndv_display/timeseries.py :: TimeSeriesRegressionRenderer` + `mndv_display/base.py :: BaseRenderer` helpers

## Goal

Bring the text renderer's two new affordances to the time-series panel:

1. **Charge curve subplot** — always-on extra subplot below the
   existing C input/target plots, showing `q[selected_head, selected_layer,
   sample, t]` vs `t` for the clicked sample. Vertical line at the
   clicked `seq_pos`.
2. **Head-activity strip** — a thin colored bar below the charge curve
   showing, for each `t`, the head whose charge at the clicked layer has
   the most extreme rank. Three modes (mirrors text renderer):
   - `Heads: top +q` — head with the most positive rank
   - `Heads: top -q` — head with the most negative rank
   - `Heads: top |q|` — head with the largest |q| rank
   Default is `Heads: none` (no strip).
3. **Layer / head navigation sliders** — same shape as the text renderer:
   click a point → sliders snap to the clicked `(layer_idx, head)`,
   then user can scrub through layers/heads without re-clicking.

## Why

Same motivation as the text H-coloring: the user wants to know which
heads care about which time ranges, and to scrub through layers without
losing the clicked sample. Time-series shares the same `(sample_idx,
layer_idx, seq_pos)` label space, so the rank-cache logic transfers
directly.

## Refactor (do first)

The text renderer's `_ensure_layer_ranks` / `_heads_per_token` and
their state (`_L`, `_H`, `_rank_cache`, `_layer_indices_cache`) are
generic — they work on any renderer that has a `(sample_idx, layer_idx,
seq_pos)` label triple and per-head charges. Pull them up into
`BaseRenderer` so the time-series renderer can reuse them:

- Move `_ensure_layer_ranks` to `BaseRenderer`. Unchanged.
- Move `_heads_per_token` to `BaseRenderer`, rename to
  `_heads_per_seq_pos(sample_idx, layer_idx, T, mode)`. Same logic.
- Move `_L`, `_H`, `_rank_cache`, `_layer_indices_cache` initialization
  to `BaseRenderer.__init__`.
- Compute `_L` and `_H` and clear caches inside `BaseRenderer.attach`,
  before `_on_loaded`. Keeps subclasses from each having to repeat the
  discovery code.
- Update `TextClassificationRenderer._on_loaded` to drop the now-base
  setup; it just configures sliders and clears the sentence panel.

## Plan — `TimeSeriesRegressionRenderer` UI

```
[Header: sample_idx, seq_pos, target_true/pred]
[Heads: <combo>]                ← new
[Layer: <slider>  <value>]      ← new
[Head:  <slider>  <value>]      ← new
[Figure:
   - subplot 1..C: input/target series (existing)
   - subplot C+1: charge curve q[head_slider, layer_slider, sample, t]
   - subplot C+2: head-activity strip (only if mode != none)
]
[Status]
```

### Mode combo

```
HEADS_NONE = "None"
HEADS_TOP_POS = "Heads: top +q"
HEADS_TOP_NEG = "Heads: top -q"
HEADS_TOP_ABS = "Heads: top |q|"
```

Mapping to rank modes is the same dict as the text renderer.

### Charge curve subplot

Always rendered when `nd.pkl` has charges. Use
`_charges_per_token(sample_idx, layer_slider, head_slider, T)` (same
helper as the text renderer's heatmap path). Plot as a thin line with
fill-between and zero-line. Vline at the clicked `seq_pos`.

If charges aren't available (no `nd.pkl` / no `charges` dict), skip the
subplot silently.

### Head-activity strip

Only rendered when mode != none. Use `_heads_per_seq_pos(sample_idx,
layer_slider, T, mode)`. Render as a row of `T` colored squares using
`gen_color_16_colors()[0]` palette. Out-of-data positions (-1) get a
neutral gray `#444`. Vline at the clicked `seq_pos`.

### Slider behavior

- Layer slider drag → re-fetch charge curve (uses new layer) and
  re-pick heads (rank cache rebuilds for the new layer if not cached).
- Head slider drag → re-fetch charge curve (uses new head). Strip is
  unaffected (mode picks heads itself).
- On click → snap both sliders silently to clicked `(layer_idx, head)`
  before redraw.

## Verification checklist

- [x] `py_compile display_client.py` (after refactor + new renderer code)
- [ ] Load climate (or peaks) dataset; click a point.
- [ ] Charge curve subplot appears showing the per-t curve for the
      clicked head + layer; vline at clicked seq_pos.
- [ ] Drag layer slider → curve recomputes for new layer; vline stays
      where it was on the time axis (curve changes underneath).
- [ ] Drag head slider → curve recomputes; if mode is set, strip stays
      the same (mode picks heads itself).
- [ ] Switch mode to `Heads: top +q` → strip appears below charge curve;
      colored squares correspond to gen_color_16_colors palette.
- [ ] Switch to `Heads: top -q` and `Heads: top |q|` — strip changes.
- [ ] Switch back to None → strip hides.
- [ ] Text renderer still works (regression check after BaseRenderer
      refactor): click in IMDB-style dataset, head modes still color
      tokens correctly.

## Files

| File | Change |
|------|--------|
| `display_client.py` | refactor `BaseRenderer` (move rank/head helpers up); extend `TimeSeriesRegressionRenderer` with combo + sliders + charge curve + head strip |

No host changes (`mndv.py` unaffected). No new ZMQ message. No data
format change.
