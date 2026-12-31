@echo off
title Drone cockpit - close this window to stop
wsl -d Ubuntu-24.04 --cd "%~dp0." bash simulation/cockpit.sh %*
if errorlevel 1 pause
