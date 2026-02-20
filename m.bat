@echo off

wsl exit
if exist "%~dp0user_conda_path.bat" (
    call "%~dp0user_conda_path.bat"
) else (
    call d:\development\miniforge3\condabin\conda.bat activate mursvis_3.12
)
python mndv.py
