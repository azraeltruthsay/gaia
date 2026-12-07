# Register gaia-hostbridge as a per-user logon task (no admin needed), and start it.
# Remove with: Unregister-ScheduledTask -TaskName gaia-hostbridge -Confirm:$false
$ErrorActionPreference = 'Stop'
$exe = Join-Path $env:LOCALAPPDATA 'gaia-hostbridge\gaia-hostbridge.exe'
if (-not (Test-Path $exe)) { throw "build first: $exe missing" }
$user = "$env:USERDOMAIN\$env:USERNAME"
$action    = New-ScheduledTaskAction -Execute $exe
$trigger   = New-ScheduledTaskTrigger -AtLogOn -User $user
$settings  = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
               -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) `
               -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName 'gaia-hostbridge' -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description 'GAIA host bridge helper (bead 8xr4.2)' -Force | Out-Null
Start-ScheduledTask -TaskName 'gaia-hostbridge'
"registered and started gaia-hostbridge"
