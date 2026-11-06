@echo off
rem experiment_2, model granite4.1:3b: full grid (486 groups, 1134 requests), estimated about 3.1 h.
rem Starts a detached background session; resumes where an earlier session stopped.
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -File src\start_collection.ps1 -Script collect2.py -Experiment experiment_2 -Model granite3b -Hours 4
pause
