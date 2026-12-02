@echo off
setlocal
if not defined QUERY_GUI_PYTHON set "QUERY_GUI_PYTHON=python"
echo Open http://127.0.0.1:8781/ after startup. Keep this terminal open.
"%QUERY_GUI_PYTHON%" "%~dp0launch.py" %*
pause
