@echo off
rem Run the web UI under drumwizard.supervisor (restarts it, backs off on a crash loop, writes the rotating server.log).
rem If the supervisor itself ever dies, start it again after 30 s. Used by the logon task (install-autostart.ps1).
rem usage: run-server.cmd HOST PORT
set "ROOT=%~dp0.."
set "DIR=%LOCALAPPDATA%\DrumWizard"
if not exist "%DIR%" mkdir "%DIR%"
:loop
"%ROOT%\.venv\Scripts\python.exe" -m drumwizard.supervisor %1 %2 >> "%DIR%\supervisor.err" 2>&1
ping -n 31 127.0.0.1 > nul
goto loop
