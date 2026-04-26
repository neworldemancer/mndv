# Charge Percentile Range Filter (Filter tab)

**Status**: Open
**Priority**: High — v3.7.x release scope

## Goal

Add a **charge percentile range selector** (`from`, `to`) to the Filter tab (tab 4 in
`mndv.py`, "Filter"). Lets the user mask points by charge value percentile on a
**log-scale** ruler with finer resolution in the interesting middle band and coarser
resolution at the extreme tails — useful because charge values span many orders of
magnitude.

The selection composes with existing label filters: the broadcast point mask is the
**AND** of label-filter mask and percentile-range mask.

---

## Spec (clarified)

- Operate in **CDF (quantile) space**, not in raw charge units, so the cut is independent
  of each head's particular charge magnitude
- Uniform **log-tail** scale: slider position `s ∈ [−8, +8]` maps to quantile `q`:
  - `s ≤ 0`: `q = 10^s` (extreme low tail at `s = −8` → `q = 10⁻⁸`)
  - `s ≥ 0`: `q = 1 − 10^−s` (extreme high tail at `s = +8` → `q = 1 − 10⁻⁸`)
  - `s = 0`: `q = 0.5` (median)
- Selected range: `[q_lo, q_hi]` → mask = `(charge ≥ quantile(q_lo)) & (charge ≤ quantile(q_hi))`
- Per-head: quantile computed from each head's loaded charge distribution
- Widget: range slider with two draggable handles (preferred), or two stacked sliders
  for `from` and `to` if range slider is awkward in PyQt6

---

## Step 1 — UI

- Add a "Charge percentile" group at the top of the Filter tab
  - Two selectors: `From` and `To`
  - Display the actual selected percentile value in a label (e.g., `From: 1.0e-3 %`)
  - Defaults: `0 %` to `100 %` (no filter)
- A small "Reset" button to restore full range

## Step 2 — Mask computation

- `_compute_charge_percentile_mask()`:
  - Read `charge` field from loaded data (TBD which key — confirm in `nd_data` schema)
  - Compute percentile bounds via `np.percentile(charge, [from, to])`
  - Mask = `(charge >= lo) & (charge <= hi)`
- Cache the sorted-charge array on dataset load to avoid recomputing percentiles per change

## Step 3 — Wire into existing mask pipeline

- `_compute_point_mask()` (mndv.py:1010): AND with charge-percentile mask
- `_send_point_mask()`: unchanged — pipeline already broadcasts the combined mask

## Step 4 — Reset

- `Show All` button → also reset percentile to `[0, 100]`
- Dataset load → reset both label filter and percentile filter

## Step 5 — Docs

- [ ] `docs/data_format.md` — note charge-field assumption
- [ ] `CHANGELOG.md` — v3.7.x entry

---

## Files to change

| File | Change |
|------|--------|
| `mndv.py` | Filter tab UI (percentile group), `_compute_charge_percentile_mask`, AND into `_compute_point_mask`, reset wiring |
| `docs/data_format.md` | Charge field documentation |
| `CHANGELOG.md` | Entry |
