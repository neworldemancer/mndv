@echo off
rem mNDV installer for Windows: Qt host on Windows (.venv) + Open3D render heads in WSL (.venv-wsl).
rem Double-click, or run from cmd. Re-run after every "git pull".
setlocal
cd /d "%~dp0"

echo == [1/4] uv (Python + package manager)
where uv >nul 2>nul
if errorlevel 1 (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex" || goto :fail
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

rem A Linux-layout .venv here is the old WSL env (WSL now uses .venv-wsl): remove it.
if exist ".venv\pyvenv.cfg" if not exist ".venv\Scripts\" (
    echo Removing old WSL environment in .venv ^(WSL now uses .venv-wsl^)
    rmdir /s /q .venv
)

echo == [2/4] Windows host environment (.venv)
uv sync || goto :fail
uv run --no-sync python mndv_check.py --host || goto :fail

echo == [3/4] WSL
wsl.exe -e true >nul 2>nul
if errorlevel 1 (
    echo.
    echo WSL with a Linux distribution is required for the render heads.
    echo In an *administrator* terminal run:   wsl --install -d Ubuntu-24.04
    echo reboot, open "Ubuntu" once to create your user, then run install.bat again.
    goto :fail
)
set "WIN_DIR=%CD:\=/%"
for /f "delims=" %%p in ('wsl.exe -e wslpath -a "%WIN_DIR%"') do set "WSL_DIR=%%p"
if not defined WSL_DIR goto :fail

echo == [4/4] WSL render environment (.venv-wsl)
wsl.exe -e bash "%WSL_DIR%/install.sh" || goto :fail

echo.
echo == Done. Start with:  mndv.bat
if "%~1"=="" pause
exit /b 0

:fail
echo.
echo == Installation FAILED - see messages above (troubleshooting: docs\env_setup.md)
if "%~1"=="" pause
exit /b 1
