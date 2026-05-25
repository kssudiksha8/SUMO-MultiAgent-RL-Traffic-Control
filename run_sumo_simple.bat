@echo off
REM Simple script to run SUMO - fixed version
cd /d "%~dp0Agents"
echo Starting SUMO GUI...
echo Current directory: %CD%
echo.
echo Click Start button to begin vehicle flow!
echo.
sumo-gui -c double.sumocfg
if errorlevel 1 (
    echo.
    echo ERROR: Could not start SUMO
    echo Trying alternative path...
    if exist "C:\Program Files (x86)\Eclipse\Sumo\bin\sumo-gui.exe" (
        "C:\Program Files (x86)\Eclipse\Sumo\bin\sumo-gui.exe" -c double.sumocfg
    ) else (
        echo Please install SUMO or add to PATH
        pause
    )
)
