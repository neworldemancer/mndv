@echo off
REM Run PyTorch model training/inference in mursvis_3.14 environment
REM Usage: run_torch.bat <input_pickle> <output_pickle>

setlocal

set INPUT_PKL=%1
set OUTPUT_PKL=%2

if "%INPUT_PKL%"=="" (
    echo Usage: run_torch.bat ^<input_pickle^> ^<output_pickle^>
    exit /b 1
)

if "%OUTPUT_PKL%"=="" (
    echo Usage: run_torch.bat ^<input_pickle^> ^<output_pickle^>
    exit /b 1
)

REM Activate conda environment and run torch script
call d:\development\miniforge3\condabin\conda.bat activate mursvis_3.14
if errorlevel 1 (
    echo Failed to activate mursvis_3.14 environment
    exit /b 1
)

python "%~dp0generate_datasets_torch.py" "%INPUT_PKL%" "%OUTPUT_PKL%"
set RESULT=%errorlevel%

call conda deactivate

exit /b %RESULT%
