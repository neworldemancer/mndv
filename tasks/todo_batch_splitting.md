# Batch-Split MuRS Imports → Per-Batch Dataset Folders

**Status**: Open — design agreed (2026-04-27); implementation pending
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

- [ ] Add `--batch-size N` to the MuRS import group (default: unset = current
      single-output behavior; preserves existing CLI invocations)
- [ ] When set: refuse to combine with `--batch-start` / `--n-batch-samples`
      (mutually exclusive)
- [ ] Compute chunk count `n_chunks = ceil(B / N)` from the loaded NPZ shape
- [ ] Loop chunks: call `convert_murs_to_mndv(..., batch_start=k*N,
      n_batch_samples=N)` redirected to `datasets/<name>/b{k:03d}/`
- [ ] Refactor `convert_murs_to_mndv` so `tgt_dir` is a parameter (currently
      hard-coded to `datasets/<source_stem>/`); container creation moves to
      caller

### Step 2 — Loader descent

- [ ] In the dataset-picker scan path (find via `DatasetDialog` and
      `_on_load_data` in `mndv.py`): detect "batch container" (`bNNN/` subdirs
      + no `nd.pkl`) and either
      - flatten in the picker as `<name> / b000`, `<name> / b001`, … entries,
        each pointing to the child dir, OR
      - render as a tree with the parent as a group label
- [ ] The actual load path stays the same — once a child `bNNN/` is selected,
      `_on_dataset_selected(child_path)` runs unchanged

### Step 3 — Display-client awareness

- [ ] `image_display_client.py` already loads from `Path(data_dir) /
      samples_file` where `data_dir` is the dataset directory broadcast by
      `LOAD_FRAMES_FILE`. Confirm it gets the **child** `bNNN/` dir, not the
      parent — should "just work" if the host sends the full child path.
- [ ] `mndv_cli.py` (head_renderer) already reads `nd.pkl` from
      `file_path.parent.parent` — confirm this is `bNNN/` not `<name>/`.

### Step 4 — Docs

- [ ] `docs/data_format.md` — describe the batch container convention (one
      paragraph + tree diagram)
- [ ] `docs/datasets.md` — document `--batch-size`, examples
- [ ] `CHANGELOG.md` — v3.7.x entry

### Step 5 — Verify

- [ ] Pick one MuRS NPZ, run `--import-murs <f> --batch-size 8`, confirm
      `datasets/<name>/b000/.../b{N-1}/` all populate
- [ ] Open NDV → load picker shows the batches → load `b002` → renders
      correctly with samples on point query
- [ ] Re-run with `--force` overwrites only the per-batch dirs, not unrelated
      siblings

---

## Open questions (to confirm before coding)

- [ ] Picker UI: flat `<name> / bNNN` entries vs expandable tree? Tree feels
      cleaner but adds dialog complexity — flat is one-liner change.
- [ ] If the user re-runs with a different `--batch-size`, do we wipe the
      whole container and rewrite, or refuse and require `--force`?
- [ ] Should sample arrays be normalized to `samples.pkl` even when the source
      doesn't carry them (e.g. just labels)? — current behavior is "skip if
      absent", probably keep.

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
