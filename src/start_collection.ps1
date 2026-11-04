# Start collect.py as a detached background process.
#
# The process is created through WMI (Win32_Process.Create), so it is not a child
# of this terminal or of Claude Code and keeps running when they are closed.
# It uses pythonw.exe, so no console window is shown.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File src\start_collection.ps1
#   powershell -ExecutionPolicy Bypass -File src\start_collection.ps1 -Experiment experiment_1 -Hours 8
#   powershell -ExecutionPolicy Bypass -File src\start_collection.ps1 -Limit 5   # short test
#   powershell -ExecutionPolicy Bypass -File src\start_collection.ps1 -Script collect2.py -Experiment experiment_2

param(
    [string]$Experiment = "experiment_1",
    [double]$Hours = 8,
    [int]$Limit = 0,
    [string]$Script = "collect.py",
    [string]$ExtraArgs = ""   # passed through, e.g. "--passes 6" or "--dry 10"
)

$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root "venv\Scripts\pythonw.exe"
$target = Join-Path $root "src\$Script"
$log = Join-Path $root "results\logs\$Experiment.log"

$cmd = "`"$python`" `"$target`" --experiment $Experiment --hours $Hours"
if ($Limit -gt 0) { $cmd += " --limit $Limit" }
if ($ExtraArgs) { $cmd += " $ExtraArgs" }

$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create `
    -Arguments @{ CommandLine = $cmd; CurrentDirectory = $root }
if ($result.ReturnValue -ne 0) {
    Write-Error "Start failed (Win32_Process.Create returned $($result.ReturnValue))"
    exit 1
}
Write-Output "Started $Script for '$Experiment' as PID $($result.ProcessId)."
Write-Output "Progress: Get-Content `"$log`" -Tail 20 -Wait"
Write-Output "Stop:     powershell -ExecutionPolicy Bypass -File src\stop_collection.ps1 -Experiment $Experiment"
