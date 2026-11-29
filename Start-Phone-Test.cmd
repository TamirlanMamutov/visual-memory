@echo off
rem Double-click to start the manual test for a phone: the page opens with a QR code to scan.
cd /d "%~dp0"
set "PY=%CS230_PYTHON%"
if not defined PY if exist "..\cs230-venv\env\Scripts\python.exe" set "PY=..\cs230-venv\env\Scripts\python.exe"
if not defined PY if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY set "PY=python"
echo Starting the manual test server (keep this window open; close it to stop)...
"%PY%" -u eagle_manual.py --phone
echo.
echo The server stopped. The messages above say why.
pause
