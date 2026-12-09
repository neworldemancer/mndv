# Dataset Generation — All Trained Models

**Status**: Open
**Priority**: High — needed for final project evaluation / conclusion
**Touches**: `generate_datasets.py`, `datasets_config.yml`, `envs/torch/` (FCN/CNN)

## Goal

Run the dataset generation pipeline for all trained models to produce NDV-ready datasets
for visualization and analysis.

---

## Step 1 — Inventory trained models

- [ ] List all trained model checkpoints (location, name, type)
- [ ] Confirm `generate_datasets.py` config covers each model
  - Check `datasets_config.yml` entries
  - Add missing entries as needed

---

## Step 2 — Run generation

- [ ] Run `generate_datasets.py` for each model (or batch if supported)
- [ ] Confirm output datasets land in `datasets/<model_name>/`
- [ ] Spot-check each: load in NDV, confirm points + labels render correctly

---

## Step 3 — Verify with field selector (v3.7.5)

- [ ] Load each dataset and check `link_layers` and `link_sequence` modifiers render cleanly
- [ ] Flag any dataset where layer/seq structure is missing or `_next_layer_map` /
      `_next_seq_map` build fails

---

## Notes

- DS routing through `generate_datasets.py` for *named vector field dicts* is deferred
  (next iteration after v3.7.5) — not needed for this run; client already accepts dict input
- If any model requires a new data format, capture in `docs/data_format.md`
- Optional: save static diagnostic PNGs per imported dataset (charge histogram, label
  coverage, per-sample sequence) — moved here from the archived
  `completed_20261209_synth_dataset_viz.md`; interactive equivalents already exist in the
  display clients
