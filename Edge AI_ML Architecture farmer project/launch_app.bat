@echo off
title Edge AI Smart Agriculture Dashboard
cd /d "%~dp0"
echo ==================================================
echo   Starting Edge AI Farmer Dashboard Server...
echo ==================================================
echo Opening browser at http://127.0.0.1:5000 ...
start "" "http://127.0.0.1:5000"
python app.py
pause
