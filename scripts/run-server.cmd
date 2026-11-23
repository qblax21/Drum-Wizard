@echo off
rem Run drumwizard-ui and start it again 30 s after it stops. Used by the logon task (install-autostart.ps1).
rem usage: run-server.cmd HOST PORT
set "ROOT=%~dp0.."
set "LOG=%LOCALAPPDATA%\DrumWizard\server.log"
if not exist "%LOCALAPPDATA%\DrumWizard" mkdir "%LOCALAPPDATA%\DrumWizard"
:loop
"%ROOT%\.venv\Scripts\drumwizard-ui.exe" --host %1 --port %2 >> "%LOG%" 2>&1
ping -n 31 127.0.0.1 > nul
goto loop
