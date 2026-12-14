Help the user launch NDV Display.

## Check environment first

- Windows: `.venv/Scripts/python.exe` exists → installed ✓.
  Otherwise: run `install.bat` (also after every `git pull`).
- macOS / Linux: `.venv/bin/python` exists → installed ✓. Otherwise `./install.sh`.
- Self-check any time: `uv run python mndv_check.py`.

## Launch instructions to give the user

**Windows:** `mndv.bat` (alias `m.bat`)
**macOS / Linux:** `./mndv.sh` (alias `./m.sh`)
Everything runs natively (one render-head process per viewport).

Legacy: if no `.venv` exists but `user_conda_path.bat/.sh` does, the launchers activate that conda env.

## Usage after launch

1. Set number of heads (0–16) and points in the UI
2. Click **Test** to spawn render clients and generate test data
3. Clients connect automatically and render into viewports
4. Adjust rendering options (View tab), camera, animation, color/norm modes (Display tab)
5. Load your own data via **Load** button (Data tab) — point to a directory with `nd.pkl`
6. Set heads to **0** and click **Test** to destroy all clients

## Troubleshooting

- **Blank viewports** — check `logs/client_*.log` and `logs/client_*.out` (raw head output); re-run the installer
- **Blank viewports** — clients may not have connected yet; wait a few seconds or click Render All
- **Port conflict** — host auto-increments port (5555→5556→…); check logs/ for actual port used
- **Install problems** — see `docs/env_setup.md#troubleshooting`
