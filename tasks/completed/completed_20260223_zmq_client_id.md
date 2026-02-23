# Fix Strange ZMQ Client ID Management

**Status**: Completed (2026-02-23)
**Priority**: Medium

---

## Problem Summary

Render clients register with an **int** ID (`0, 1, 2, ...`); display clients with a **str**
(`"display-image"`). This caused: wrong signal type declarations, O(n) reverse-lookups,
implicit rather than explicit display-client guards, and asymmetric client_id in messages.

---

## Steps

- [x] **Step 1 — Add `_id_to_identity` reverse dict in `ZMQHostThread`** (`mndv_zmq.py`)
  - Replace O(n) scan with O(1) dict lookup in `_drain_outgoing`
  - Populated on both `REGISTER` and `REGISTER_DISP`
  - Cleaned up in `remove` action

- [x] **Step 2 — Fix signal type declarations** (`mndv_zmq.py`)
  - `image_received = pyqtSignal(object, bytes, tuple, float)` (was `int`)
  - `response_received = pyqtSignal(object, dict)` (was `int`)

- [x] **Step 3 — Guard display-client events in `mndv.py`**
  - `_on_image_received`: early return if `not isinstance(client_id, int)`
  - `_on_response_received`: same guard

- [x] **Step 4 — Unify display client ID** (`image_display_client.py`)
  - `_send()` now uses `self.client_id` (`"display-image"`) instead of `self.client_name` (`"image"`)
  - Makes stored id and ZMQ identity consistent

---

## Files Changed

| File | Change |
|------|--------|
| `mndv_zmq.py` | `_id_to_identity` reverse dict; `object` signal types |
| `mndv.py` | `isinstance(client_id, int)` guards in both handlers |
| `image_display_client.py` | Full identity as message `client_id`; fixed `>= 0` check |
