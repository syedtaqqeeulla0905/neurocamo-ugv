@echo off
TITLE YOLOv8-Nano Baseline Dashboard (Laptop GPU)
cd /d "%~dp0"
set PYTHON_EXE=%~dp0..\neurocamo\venv\Scripts\python.exe
"%PYTHON_EXE%" "%~dp0app.py"
pause
