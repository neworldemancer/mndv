Run Python in the mndv project.

1. Use the project venv's interpreter directly (the one env for host, render heads and display clients,
   created by `install.bat`):
       .venv/Scripts/python.exe <args>
   If `.venv/Scripts/python.exe` is missing, ask the user to run `install.bat` (or run `uv sync`).

2. On Windows never import open3d after PyQt6 in one process (Open3D 0.20 DLL init fails) — keep them apart.

3. NEVER use `conda activate` / conda.bat from bash; NEVER `cmd.exe /c` unless necessary.

Example uses:
   # Syntax check a file
   .venv/Scripts/python.exe -m py_compile mndv.py && echo OK

   # Run a script
   .venv/Scripts/python.exe generate_datasets.py

   # Import-check a module
   .venv/Scripts/python.exe -c "import mndv_zmq; print('OK')"

   # Installation self-check
   .venv/Scripts/python.exe mndv_check.py --host --render
