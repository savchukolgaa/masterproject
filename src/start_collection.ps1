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
#   powershell -ExecutionPolicy Bypass -File src\start_collection.ps1 -Script collect2.py -Experiment experiment_2 -Model granite3b -Hours 4
#   (or double-click start_exp2_granite3b.bat / start_exp2_lfm3.bat / start_exp2_granite8b.bat)

param(
    [string]$Experiment = "experiment_1",
    [double]$Hours = 8,
    [int]$Limit = 0,
    [string]$Script = "collect.py",
    [string]$Model = "",     # collect2.py: lfm3, granite3b or granite8b (one session per model)
    [string]$ExtraArgs = ""   # passed through, e.g. "--passes 6" or "--dry 10"
)

$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root "venv\Scripts\pythonw.exe"
$target = Join-Path $root "src\$Script"
$logName = if ($Model) { "${Experiment}_$Model" } else { $Experiment }   # collect2.py: one log per model
$log = Join-Path $root "results\logs\$logName.log"

$cmd = "`"$python`" `"$target`" --experiment $Experiment --hours $Hours"
if ($Limit -gt 0) { $cmd += " --limit $Limit" }
if ($Model) { $cmd += " --model $Model" }
if ($ExtraArgs) { $cmd += " $ExtraArgs" }

$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create `
    -Arguments @{ CommandLine = $cmd; CurrentDirectory = $root }
if ($result.ReturnValue -ne 0) {
    Write-Error "Start failed (Win32_Process.Create returned $($result.ReturnValue))"
    exit 1
}
Write-Output "Started $Script $Model for '$Experiment' as PID $($result.ProcessId)."
Write-Output "Progress: Get-Content `"$log`" -Tail 20 -Wait"
Write-Output "Stop:     powershell -ExecutionPolicy Bypass -File src\stop_collection.ps1 -Experiment $Experiment"
