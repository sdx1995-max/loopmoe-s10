@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:7899/
.venv\Scripts\python.exe scripts\serve_ui.py --port 7899
