@echo off
rem experiment_2: progress per model, then the last log lines.
cd /d "%~dp0"
venv\Scripts\python.exe src\collect2.py --status --experiment experiment_2
echo.
powershell -Command "if (Test-Path results\logs\experiment_2.log) { Get-Content results\logs\experiment_2.log -Tail 5 }"
pause
