@echo off
rem experiment_2: progress per model, then the last lines of each model log.
cd /d "%~dp0"
venv\Scripts\python.exe src\collect2.py --status --experiment experiment_2
for %%m in (granite3b lfm3 granite8b) do if exist results\logs\experiment_2_%%m.log (echo. & echo --- experiment_2_%%m.log & powershell -Command "Get-Content results\logs\experiment_2_%%m.log -Tail 5")
pause
