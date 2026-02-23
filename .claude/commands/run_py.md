Run Python in the mndv project.

1. Read `user_conda_path.bat` in the project root.
   It contains a line like:
       call C:\Users\Mykhailo\miniforge3\condabin\conda.bat activate mursvis_3.12
   Extract the conda root: remove the leading `call ` and the trailing
   `\condabin\conda.bat activate mursvis_3.12`.
   On this machine: C:\Users\Mykhailo\miniforge3

2. Form the Python executable path:
       {conda_root}\envs\mursvis_3.12\python.exe
   On this machine: C:\Users\Mykhailo\miniforge3\envs\mursvis_3.12\python.exe

3. In the Bash tool use forward slashes (bash on Windows handles them):
       "C:/Users/Mykhailo/miniforge3/envs/mursvis_3.12/python.exe" <args>

4. NEVER use `conda activate` — it takes 30+ seconds and will time out.
   NEVER call conda.bat directly from bash — bat files don't run in bash.
   NEVER use `cmd.exe /c` unless absolutely necessary (wide-char output).

Example uses:
   # Syntax check a file (auto-approved — use this form)
   C:/Users/Mykhailo/miniforge3/envs/mursvis_3.12/python.exe -m py_compile mndv.py && echo OK

   # Run a script
   "C:/Users/Mykhailo/miniforge3/envs/mursvis_3.12/python.exe" generate_datasets.py

   # Import-check a module
   "C:/Users/Mykhailo/miniforge3/envs/mursvis_3.12/python.exe" -c "import mndv_zmq; print('OK')"
