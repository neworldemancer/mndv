@echo off
rem Start mNDV on Windows (render heads are spawned in WSL). Install first: install.bat
cd /d "%~dp0"
wsl.exe -e true >nul 2>nul
if not exist ".venv\Scripts\" if exist "user_conda_path.bat" (
    rem legacy conda setup
    call "user_conda_path.bat"
    python mndv.py %*
    exit /b
)
uv run python mndv.py %*
