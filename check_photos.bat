@echo off
title Blade photo check
wsl -d Ubuntu-24.04 --cd "%~dp0." bash perception/check_photos.sh "%~1" %2
pause
