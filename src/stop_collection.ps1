# Ask a running collect.py session to stop safely.
#
# Creates results\logs\<experiment>.stop. The collector checks for this file before
# each run, so the current run finishes and is saved, then the session ends and
# writes its summary. This can take up to about two minutes.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File src\stop_collection.ps1 [-Experiment experiment_1]

param([string]$Experiment = "experiment_1")

$root = Split-Path $PSScriptRoot -Parent
$logs = Join-Path $root "results\logs"
$pidFile = Join-Path $logs "$Experiment.pid"

if (-not (Test-Path $pidFile)) {
    Write-Output "No running session found for '$Experiment' (no PID file)."
    exit 0
}
New-Item -ItemType File -Force -Path (Join-Path $logs "$Experiment.stop") | Out-Null
Write-Output "Stop requested for '$Experiment' (PID $(Get-Content $pidFile))."
Write-Output "The current run will finish first. Check: Get-Content `"$logs\$Experiment.log`" -Tail 5"
