@echo off

echo =====================================
echo Starting SUMO GUI
echo =====================================

echo Current directory: %CD%
echo Config file: double.sumocfg
echo.

echo Click Start button to begin vehicle flow!
echo.

sumo-gui -c double.sumocfg

pause