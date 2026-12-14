@echo off
rem Start mNDV on Windows. Install first: install.bat
cd /d "%~dp0"
if not exist ".venv\Scripts\" if exist "user_conda_path.bat" (
    rem legacy conda setup
    call "user_conda_path.bat"
    python mndv.py %*
    exit /b
)
uv run python mndv.py %*
