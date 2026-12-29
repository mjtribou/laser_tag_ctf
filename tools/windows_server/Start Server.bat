@echo off
title Laser Tag Server
cd /d "%~dp0game"
rem Each match is on the next of these arenas. The robots are led by the commanders that have learned the game.
"..\python\python.exe" -X utf8 -u start_server.py --map wormhole crossroads carousel bearpit stockyard --commanders learned
if %errorlevel%==0 exit /b
echo.
echo The server has stopped. server-log.txt says more.
pause
