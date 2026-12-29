@echo off
title Laser Tag
cd /d "%~dp0game"
echo Starting Laser Tag. The first start can take a minute...
echo Leave this window open while you play.
"..\python\python.exe" -X utf8 -u client.py > "..\log.txt" 2>&1
if %errorlevel%==0 exit /b
echo.
echo The game stopped because of a problem. The end of log.txt:
echo ------------------------------------------------------
powershell -NoProfile -Command "Get-Content -Tail 15 '..\log.txt'"
echo ------------------------------------------------------
echo If it mentions OpenGL, graphics or "open window", install this free Microsoft Store app and try again:
echo     OpenCL, OpenGL, and Vulkan Compatibility Pack
pause
