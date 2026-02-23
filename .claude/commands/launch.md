Help the user launch NDV Display.

## Check environment first

1. Read `user_conda_path.bat` in the project root (if it exists).
   It contains the machine-local conda path, e.g.:
       call C:\Users\Mykhailo\miniforge3\condabin\conda.bat activate mursvis_3.12
   If the file is missing, the default path from `m.bat` is used:
       d:\development\miniforge3\condabin\conda.bat

2. Confirm the env is set up:
   - `user_conda_path.bat` (or `user_conda_path.sh`) exists → custom path configured ✓
   - File missing → user should create it if conda isn't at the default path

## Launch instructions to give the user

**Windows (cmd):**
```batch
m.bat
```

**Git Bash / WSL:**
```bash
./m.sh
```

Both scripts:
- Check for `user_conda_path.bat` / `user_conda_path.sh` and use that path if present
- Fall back to `d:\development\miniforge3\condabin\conda.bat`
- Activate `mursvis_3.12` environment
- Start WSL (Windows only, ensures WSL IP detection works)
- Run `python mndv.py`

## Usage after launch

1. Set number of heads (0–16) and points in the UI
2. Click **Test** to spawn render clients and generate test data
3. Clients connect automatically and render into viewports
4. Adjust rendering options (View tab), camera, animation, color/norm modes (Display tab)
5. Load your own data via **Load** button (Data tab) — point to a directory with `nd.pkl`
6. Set heads to **0** and click **Test** to destroy all clients

## Troubleshooting

- **"Could not find WSL adapter IP"** — WSL isn't started; run `wsl --status` or let `m.bat` handle it
- **Blank viewports** — clients may not have connected yet; wait a few seconds or click Render All
- **Port conflict** — host auto-increments port (5555→5556→…); check logs/ for actual port used
- **Missing `user_conda_path.bat`** — create it with the correct path for this machine
  (see `docs/env_setup.md`)
