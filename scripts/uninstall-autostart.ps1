# Remove the logon task made by install-autostart.ps1 (and stop the copy it is running).
param([string]$TaskName = "DrumWizardUI")
if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    # the task only started a launcher: also stop the restart loop, the supervisor and the server it left running
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run-server\.cmd|drumwizard\.supervisor|drumwizard\.server' -and $_.ProcessId -ne $PID } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Write-Host "Removed task '$TaskName'."
} else {
    Write-Host "No task named '$TaskName'."
}
