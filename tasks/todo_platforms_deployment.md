# ToDo for v3.7.x Release

**Status**: Partially open — needs verification
**Touches**: `install.sh`, `mndv_check.py`, `pyproject.toml`; verify with `uv run pytest` + `tests/e2e_heads.py` on the Mac

- [ ] Test on Mac — `./install.sh && ./mndv.sh`; Open3D 0.20 offscreen render works (`install.sh` + self-check + render client smoke test pass); full GUI run still to verify
- [x] Windows with Open3D 0.20, native heads (no WSL): `install.bat`, self-check, host → heads e2e, profile (v3.8.0)
- [ ] Native Linux GPU machine with Open3D 0.20 (Vulkan): `./install.sh`, `./mndv.sh`, profile
- [x] Test on workstation
- [ ] Package for distribution (pip) via CI in GitHub Actions (Mac only?)
