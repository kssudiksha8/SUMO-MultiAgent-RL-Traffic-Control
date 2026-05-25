@echo off
REM Run SUMO GUI with double.sumocfg from correct directory
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
set "CONFIG_FILE=%SCRIPT_DIR%Agents\double.sumocfg"

echo ========================================
echo Starting SUMO GUI
echo ========================================
echo.
echo Project directory: %SCRIPT_DIR%
echo Config file: %CONFIG_FILE%
echo.

REM Check if config file exists
if not exist "%CONFIG_FILE%" (
    echo ERROR: Configuration file not found!
    echo Expected: %CONFIG_FILE%
    echo.
    echo Please ensure you're running from the project root directory.
    echo.
    pause
    exit /b 1
)

echo [OK] Configuration file found
echo.

REM Change to Agents directory for relative paths to work
cd /d "%SCRIPT_DIR%Agents"

REM Try to find SUMO
where sumo-gui >nul 2>&1
if errorlevel 1 (
    echo WARNING: sumo-gui not found in PATH
    echo.
    echo Trying common SUMO installation paths...
    if exist "C:\Program Files (x86)\Eclipse\Sumo\bin\sumo-gui.exe" (
        echo Found SUMO at: C:\Program Files (x86)\Eclipse\Sumo\bin\sumo-gui.exe
        "C:\Program Files (x86)\Eclipse\Sumo\bin\sumo-gui.exe" -c double.sumocfg
    ) else if exist "C:\Program Files\Eclipse\Sumo\bin\sumo-gui.exe" (
        echo Found SUMO at: C:\Program Files\Eclipse\Sumo\bin\sumo-gui.exe
        "C:\Program Files\Eclipse\Sumo\bin\sumo-gui.exe" -c double.sumocfg
    ) else (
        echo ERROR: Could not find SUMO installation
        echo Please install SUMO or add it to your PATH
        echo Download from: https://www.eclipse.org/sumo/
        echo.
        pause
        exit /b 1
    )
) else (
    echo [OK] SUMO found in PATH
    echo.
    echo Starting SUMO GUI...
    echo Click the Start button to begin vehicle flow!
    echo.
    sumo-gui -c double.sumocfg
)

if errorlevel 1 (
    echo.
    echo ERROR: SUMO GUI failed to start
    echo.
    pause
)

endlocal
