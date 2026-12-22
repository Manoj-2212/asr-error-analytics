@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The application is not installed yet. Starting the installation.
    call "scripts\setup_windows.bat"
)
if not exist ".venv\Scripts\python.exe" exit /b 1
echo Opening ASR Error Analytics in your browser. Close this window to stop it.
".venv\Scripts\python.exe" -m streamlit run app\main.py --server.address localhost
pause
