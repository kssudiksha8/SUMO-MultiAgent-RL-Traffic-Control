@echo off
echo Testing SUMO Configuration...
echo.
cd /d "%~dp0Agents"
echo Current directory: %CD%
echo.
echo Checking files:
if exist "double.sumocfg" (echo [OK] double.sumocfg exists) else (echo [ERROR] double.sumocfg NOT FOUND)
if exist "double.net.xml" (echo [OK] double.net.xml exists) else (echo [ERROR] double.net.xml NOT FOUND)
if exist "double.rou.xml" (echo [OK] double.rou.xml exists) else (echo [ERROR] double.rou.xml NOT FOUND)
echo.
echo To run SUMO GUI:
echo   sumo-gui -c double.sumocfg
echo.
echo Or from project root:
echo   sumo-gui -c Agents\double.sumocfg
echo.
pause
