# Image Transfer Encoding: hex → base64

**Status**: Open
**Priority**: Low (micro-optimization)
**Touches**: `mndv_render/commands.py` (`_cmd_render` encode), `mndv_zmq.py` (decode); same pattern for point masks in `mndv_host/filters.py`

## Goal

Switch image transfer from `.hex()` to `base64` encoding to reduce JSON payload size
by ~33%. Before doing so, run an explicit benchmark to confirm the gain is real and
measure where time is spent.

---

## Background

Current: `img.tobytes().hex()` in `_cmd_render` (mndv_cli.py:795)
Proposed: `base64.b64encode(img.tobytes()).decode('ascii')`

Size comparison for 800×600 RGB image:
- Raw: 1.44 MB
- Hex: 2.88 MB
- Base64: 1.92 MB (~33% smaller)

For 4K (3840×2160): raw 24.9 MB → hex 49.8 MB → base64 33.2 MB (~16 MB difference per frame).

---

## Steps

### Benchmark

- [ ] Write standalone benchmark script `bench_image_encoding.py`:
  - Generate random uint8 arrays at multiple sizes: 800×600, 1920×1080, 3840×2160 (3 channels)
  - For each size, measure **separately**:
    - Encode time: `tobytes().hex()` vs `base64.b64encode(...).decode('ascii')`
    - Decode time: `bytes.fromhex(s)` vs `base64.b64decode(s)`
    - JSON round-trip time: `json.dumps({'image_bytes': s})` + `json.loads(...)` for both
  - Run each measurement N=100 times, report mean ± std in ms
  - Also report encoded string size in MB
  - Output a summary table

- [ ] Run benchmark and record results in this file under "Results"

### Code change (only if benchmark confirms meaningful gain)

- [ ] In `mndv_cli.py` `_cmd_render`: switch to base64
- [ ] In host image receiver (find where `bytes.fromhex` is used on received image): switch decoder
- [ ] Add `import base64` to both files (or just client side if decode is there)
- [ ] Verify: run app, render a frame, confirm image displays correctly

### Verify

- Syntax check both changed files
- Visual check: rendered image looks correct after decoding

---

## Results

*(fill in after benchmark)*

---

## Notes

- The render itself (Open3D GPU/CPU) dominates frame time — this only helps the
  transfer/serialization leg
- At 5 FPS the WSL bridge savings would be ~5 MB/s for 800×600; at 4K it matters more
- Do not change ZMQ framing or message structure — drop-in string replacement only
