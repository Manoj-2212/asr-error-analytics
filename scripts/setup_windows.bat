@echo off
setlocal
cd /d "%~dp0.."
echo ASR Error Analytics: installation
echo.
set "PY="
for %%V in (3.13 3.12 3.14) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1 && set "PY=python"
)
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\Programs\Python\Python313" "%LOCALAPPDATA%\Programs\Python\Python312") do (
    if not defined PY if exist "%%~D\python.exe" (
        "%%~D\python.exe" -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1 && set PY="%%~D\python.exe"
    )
)
if not defined PY (
    echo Python 3.12 or newer was not found.
    echo Install 64-bit Python from https://www.python.org/downloads/windows/ and run this file again.
    pause
    exit /b 1
)
echo Using %PY%
if not exist ".venv\Scripts\python.exe" (
    %PY% -m venv .venv || goto :failed
)
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :failed
".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt || goto :failed
".venv\Scripts\python.exe" -m pip install --no-deps -e . || goto :failed
echo.
echo Installation finished. Start the application with run_app.bat
pause
exit /b 0

:failed
echo.
echo Installation failed. The message above says why. See "Troubleshooting" in README.md.
pause
exit /b 1
