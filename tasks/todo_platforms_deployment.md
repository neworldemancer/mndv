# ToDo for v3.7.x Release

**Status**: Partially open — needs verification
**Touches**: `install.sh`, `mndv_check.py`, `pyproject.toml`; verify with `uv run pytest` + `tests/e2e_heads.py` on the Mac

- [ ] Test on Mac — `./install.sh && ./mndv.sh`; key risk: Open3D OffscreenRenderer on macOS (`mndv_check.py --render`)
- [x] Test on workstation
- [ ] Package for distribution (pip) via CI in GitHub Actions (Mac only?)
