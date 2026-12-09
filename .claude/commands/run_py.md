Run Python in the mndv project.

1. Use the project venv's interpreter directly (Windows host env, created by `install.bat`):
       .venv/Scripts/python.exe <args>
   If `.venv/Scripts/python.exe` is missing, ask the user to run `install.bat` (or run `uv sync`).
   Do NOT run a bare `uv sync` inside WSL in this checkout — WSL must use `UV_PROJECT_ENVIRONMENT=.venv-wsl`.

2. WSL side (render heads) — only when needed:
       wsl bash -c "cd <wsl path of repo> && .venv-wsl/bin/python <args>"

3. NEVER use `conda activate` / conda.bat from bash; NEVER `cmd.exe /c` unless necessary.

Example uses:
   # Syntax check a file
   .venv/Scripts/python.exe -m py_compile mndv.py && echo OK

   # Run a script
   .venv/Scripts/python.exe generate_datasets.py

   # Import-check a module
   .venv/Scripts/python.exe -c "import mndv_zmq; print('OK')"

   # Installation self-check
   .venv/Scripts/python.exe mndv_check.py --host
