# Text Display — Underline Selected Token

**Status**: Open
**Priority**: low — one-liner visual polish
**Touches**: `mndv_display/text.py :: TextClassificationRenderer._repaint` only

## Goal

The currently clicked token is marked with a gold border and bold text
(`display_client.py` lines 1052-1054). Add `text-decoration:underline` so
the selection is more legible, especially when the token background color
from a coloring mode already draws the eye away from the border.

## Change

**File**: `display_client.py`, inside `TextClassificationRenderer._repaint`,
in the `if t == seq_pos:` block (currently lines 1052-1054):

```python
# before
if t == seq_pos:
    style.append("border:2px solid #ffd54a")
    style.append("font-weight:bold")

# after
if t == seq_pos:
    style.append("border:2px solid #ffd54a")
    style.append("font-weight:bold")
    style.append("text-decoration:underline")
```

Single-line addition — no logic change, no state change.

## Verification checklist

- [ ] `py_compile display_client.py`
- [ ] Load a text dataset, click a point → selected token shows bold +
      underline + gold border.
- [ ] Other tokens unaffected.

## Files

| File | Change |
|------|--------|
| `display_client.py` | +1 line in `_repaint` highlight block |
