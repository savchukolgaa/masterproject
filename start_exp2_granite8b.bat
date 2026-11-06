@echo off
rem experiment_2, model granite4.1:8b: full grid (486 groups, 1134 requests), estimated about 8.5 h.
rem Starts a detached background session; resumes where an earlier session stopped.
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -File src\start_collection.ps1 -Script collect2.py -Experiment experiment_2 -Model granite8b -Hours 11
pause
