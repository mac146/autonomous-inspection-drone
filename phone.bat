@echo off
title Phone as drone - close this window to stop
python "%~dp0phone\server.py" %*
pause
