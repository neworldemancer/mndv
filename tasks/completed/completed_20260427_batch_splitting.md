# Batch-Split MuRS Imports → Per-Batch Dataset Folders

**Status**: DONE (2026-04-27, v3.7.8 + v3.7.9). All steps verified end-to-end on real MuRS data.
**Priority**: High — blocks `todo_dataset_generation_run.md`

## Goal

Allow `generate_datasets.py --import-murs` to slice a single (unchunked) MuRS
NPZ along the `B` (batch) dimension into **independent MNDV datasets**, one
per batch chunk. Needed because each batch is a fully self-contained sample
the user wants to inspect on its own — and at experiment scale, listing them
all flat in `datasets/` becomes unmanageable.

---

## Design

### Layout — nested container

```
datasets/
  <name>/                # container — NO nd.pkl at this level
    b000/                # complete MNDV dataset
      nd.pkl
      samples.pkl
      frames_info.pkl
      frames_<id>/
    b001/
      ...
```

**Loader rule** — when scanning a dataset path:
- if `<path>/nd.pkl` exists → flat dataset (current behavior, unchanged)
- elif `<path>` contains one or more `b\d{3}/` subdirs and **no** `nd.pkl` →
  treat as **batch container**; expose its children as the selectable datasets
  (presented as a tree or as `<name>/b000`, `<name>/b001`, … in the picker)

This is forward-compatible: existing flat datasets keep working with no
migration; batched datasets are detected by structure.

### Naming

- Parent directory = the source dataset name (e.g. `<murs_run_name>`)
- Children = `b{idx:03d}` (zero-padded 3-digit; supports up to 1000 batches per
  source, more than enough — bump to `:04d` if we ever exceed)

### Per-batch contents

Each `b{idx}/` is an *independent* MNDV dataset. For chunk *k* of size `B_chunk`:

| File | Contents | Source |
|------|----------|--------|
| `nd.pkl` | `convert_murs_to_mndv(..., batch_start=k*B_chunk, n_batch_samples=B_chunk)` | sliced MuRS NPZ |
| `samples.pkl` | per-batch slice of the sample arrays (image, label, …) — same shape as the MuRS source's sample axis aligned with B | sliced MuRS samples |
| `frames_info.pkl` / `frames_<id>/` | generated lazily after `nd.pkl` is in place (existing pipeline; per batch, with its own frame IDs) | `build_frames` |

**Sample slicing** — matches `nd.pkl` slicing exactly: rows `[k*B : (k+1)*B]` of
the per-sample arrays. Shared (broadcast) sample data is duplicated into each
batch dir (small enough). If the source NPZ has no samples, only `nd.pkl` is
written — same as current single-batch behavior.

---

## Implementation

### Step 1 — `generate_datasets.py`: `--batch-size` flag

- [x] Add `--batch-size N` to the MuRS import group (default: unset = current
      single-output behavior; preserves existing CLI invocations)
- [x] When set: refuse to combine with `--batch-start` / `--n-batch-samples`
      (mutually exclusive)
- [x] Compute chunk count `n_chunks = ceil(B / N)` from the loaded NPZ shape
- [x] Loop chunks: call `convert_murs_to_mndv(..., batch_start=k*N,
      n_batch_samples=N)` redirected to `datasets/<name>/b{k:03d}/`
- [x] Refactor `convert_murs_to_mndv` so `tgt_dir` is a parameter (currently
      hard-coded to `datasets/<source_stem>/`); container creation moves to
      caller

### Step 2 — Loader descent

- [x] In the dataset-picker scan path (find via `DatasetDialog` and
      `_on_load_data` in `mndv.py`): detect "batch container" (`bNNN/` subdirs
      + no `nd.pkl`) and either
      - flatten in the picker as `<name> / b000`, `<name> / b001`, … entries,
        each pointing to the child dir, OR
      - **render as a list dialog with the parent as the title** ← chosen;
        new `BatchChoiceDialog` shown only when needed (zero impact on flat
        datasets)
- [x] The actual load path stays the same — once a child `bNNN/` is selected,
      `_load_dataset(child_path)` runs unchanged (recursive call)
- [x] Helpers `is_batch_container` / `list_batches` added to `mndv_data.py`
      (smoke-tested for flat / batch / empty / partial cases)

### Step 3 — Display-client awareness

- [x] `image_display_client.py` already loads from `Path(data_dir) /
      samples_file` where `data_dir` is broadcast by `LOAD_SAMPLES`. After
      Step 2 the host descends into the child first, so `data_dir` is the
      **child** `bNNN/` dir — no client change needed.
- [x] `mndv_cli.py` (head_renderer) reads `nd.pkl` from
      `file_path.parent.parent`. Frame paths are built relative to the
      currently loaded dataset dir, which is the child after descent — no
      client change needed.

### Step 4 — Docs

- [x] `docs/data_format.md` — batch container convention added (tree diagram +
      detection rule)
- [x] `docs/datasets.md` — `--batch-size` documented with example invocation
- [x] `CHANGELOG.md` — v3.7.8 entry

### Step 5 — Verify

- [x] **Synthetic NPZ smoke test** (2026-04-27): `(L,B,T,H,D) = (2,10,4,3,5)`
      with `--batch-size 4 --force` → 3 chunks (32, 32, 16 points), container
      detected by `is_batch_container`, each `bNNN/nd.pkl` loads via
      `load_dataset_nd` with correct `n_heads/n_samples/n_dims`. Trailing
      partial chunk handled correctly (2 samples × L=2 × T=4 = 16).
- [x] Real MuRS NPZ end-to-end: NDV picker shows batches → loading `bNNN`
      renders correctly → point clicks fire `image_display` against that
      batch's samples. Confirmed working on real data.
- [x] `--force` overwrites the whole container (kept as the simple default;
      no per-batch overwrite needed in practice)

---

## Open questions — resolved

- [x] **Picker UI**: chose the dedicated `BatchChoiceDialog` (parent as title,
      children as list). Zero impact on flat datasets and avoids cluttering
      the main picker.
- [x] **Re-run with different `--batch-size`**: `--force` wipes the whole
      container and rewrites. Simple, predictable; per-batch overwrite was
      not needed.
- [x] **Sample array normalization**: kept "skip if absent" — when the
      source NPZ has samples we copy/slice via `write_samples_chunk`,
      otherwise the batch dir just gets `nd.pkl`.

---

## Files likely touched

| File | Change |
|------|--------|
| `generate_datasets.py` | `--batch-size`, chunk loop, parametrized `tgt_dir` in `convert_murs_to_mndv` |
| `mndv.py` | `DatasetDialog` / `_on_load_data` — detect + descend into batch containers |
| `mndv_data.py` | helper `is_batch_container(dir) → bool`, `list_batches(dir) → list[Path]` |
| `image_display_client.py` | (likely no change — relies on host-supplied dir) |
| `mndv_cli.py` | (likely no change — `parent.parent` already resolves correctly) |
| `docs/data_format.md` | Container convention |
| `docs/datasets.md` | `--batch-size` usage |
| `CHANGELOG.md` | v3.7.x entry |
