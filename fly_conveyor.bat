@echo off
title Conveyor inspection - close this window to stop
wsl -d Ubuntu-24.04 --cd "%~dp0." bash conveyor/fly.sh %*
if errorlevel 1 pause
