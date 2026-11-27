@echo off
cd /d "%~dp0"
start "DK Music Backend" cmd /k ".\.venv\Scripts\python.exe server.py"
start "DK Music Vite HMR" cmd /k "npm --prefix frontend run dev"
start "" http://127.0.0.1:5173
