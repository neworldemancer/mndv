@echo off
rem mNDV installer for Windows (Qt host + Open3D render heads, all native).
rem Double-click, or run from cmd. Re-run after every "git pull".
setlocal
cd /d "%~dp0"

echo == [1/2] uv (Python + package manager)
where uv >nul 2>nul
if errorlevel 1 (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex" || goto :fail
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

rem A Linux-layout .venv here is a leftover from the old WSL setup: remove it.
if exist ".venv\pyvenv.cfg" if not exist ".venv\Scripts\" (
    echo Removing old Linux-layout .venv ^(left from the WSL setup^)
    rmdir /s /q .venv
)
if exist ".venv-wsl\" echo Note: .venv-wsl is no longer used ^(render heads run natively now^) - you can delete it.

echo == [2/2] Python environment (.venv) + self-check
uv sync || goto :fail
uv run --no-sync python mndv_check.py --host --render || goto :fail

echo.
echo == Done. Start with:  mndv.bat
if "%~1"=="" pause
exit /b 0

:fail
echo.
echo == Installation FAILED - see messages above (troubleshooting: docs\env_setup.md)
if "%~1"=="" pause
exit /b 1
