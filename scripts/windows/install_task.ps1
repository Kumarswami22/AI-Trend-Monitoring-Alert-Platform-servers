# Registers a Windows scheduled task that runs the local newsletter scheduler
# at logon (and starts it now). Requires: the project venv (.venv) and Ollama.
#
#   powershell -ExecutionPolicy Bypass -File scripts\windows\install_task.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\windows\install_task.ps1 -Uninstall
#
# Logs: data\scheduler.log. The PC must be on and awake for runs to happen.
param([switch]$Uninstall)

$ErrorActionPreference = "Stop"
$TaskName = "AI Trend Monitor"

if ($Uninstall) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "Removed scheduled task '$TaskName'."
    exit 0
}

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Pythonw = Join-Path $Root ".venv\Scripts\pythonw.exe"
$Launcher = Join-Path $Root "scripts\windows\run_scheduler.pyw"
if (-not (Test-Path $Pythonw)) { throw "Missing $Pythonw - create the venv first (see README)." }

$action = New-ScheduledTaskAction -Execute $Pythonw -Argument "`"$Launcher`"" -WorkingDirectory $Root
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$trigger.Delay = "PT2M"  # give Ollama time to start after logon
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 5)

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "AI Weekly newsletter: local scheduler (python -m app.scheduler)" -Force | Out-Null
Start-ScheduledTask -TaskName $TaskName
Write-Output "Registered and started '$TaskName'. Logs: $Root\data\scheduler.log"
