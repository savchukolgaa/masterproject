@echo off
rem experiment_2, model lfm3:1.7b-q4_K_M: full grid (486 groups, 1134 requests), estimated about 4.8 h.
rem Starts a detached background session; resumes where an earlier session stopped.
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -File src\start_collection.ps1 -Script collect2.py -Experiment experiment_2 -Model lfm3 -Hours 6
pause
