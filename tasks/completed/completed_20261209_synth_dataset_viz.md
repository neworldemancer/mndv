## Task: Synthetic dataset diagnostic plots
Date: 2026-02-24
**Status**: Done (superseded) — closed 2026-12-09. Covered by the display clients rather than a standalone diagnostics script.

For MuRS-imported datasets, save and visualize:
- scalar field plots (Q charges)
- data labels (layer_idx, seq_pos, sample_idx)
- whole sequence plot (all T positions per sample)

## Resolution (2026-12-09)

Superseded — each item is covered interactively:

- [x] **Scalar field (Q charges)** — text + time-series renderers plot per-`seq_pos` charges for the
      clicked sample/layer/head, with layer aggregation (`display_client.py`
      `_charges_per_seq_pos`, `_charges_aggregate_layers`); MuRS-side charge/distance
      distribution PNGs come from `external/run_export.py`.
- [x] **Data labels** (`layer_idx`, `seq_pos`, `sample_idx`) — carried by imported datasets
      and used for point→sample linking in all display renderers.
- [x] **Whole-sequence plot** — `TimeSeriesRegressionRenderer` draws the full sample with the
      clicked `seq_pos` marked; text renderer colors every token.

Remaining follow-ups moved:
- Charge curve / head-strip visual checks → `tasks/todo_timeseries_h_coloring.md`
- Optional static diagnostic PNGs at import time → `tasks/todo_dataset_generation_run.md` (Notes)
