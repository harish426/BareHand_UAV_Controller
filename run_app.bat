@echo off
title Hand Sign Detector Setup and Launch
echo =================================================================
echo        HAND SIGN RECOGNITION DEEP LEARNING SETUP
echo =================================================================
echo.

:: Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python is not installed or not in your PATH.
    echo Please install Python 3.8 - 3.11 and check
    echo the box to "Add Python to PATH" during installation.
    echo.
    pause
    exit /b
)

:: Create virtual environment if it doesn't exist
if not exist venv (
    echo [1/3] Creating virtual environment...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo Failed to create virtual environment. Attempting to install globally...
        goto install_global
    )
)

:activate_venv
echo [2/3] Activating virtual environment...
call venv\Scripts\activate
if %errorlevel% neq 0 (
    echo Failed to activate virtual environment. Attempting global install...
    goto install_global
)

echo [3/3] Installing/updating dependencies...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo Failed to install dependencies in virtual environment.
    pause
    exit /b
)
goto run_app

:install_global
echo [2/3] Installing dependencies globally...
python -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo Failed to install dependencies. Please run this script in an administrator shell or check your internet connection.
    pause
    exit /b
)

:run_app
echo.
echo Starting Hand Sign Detector...
echo Press 'Q' inside the camera feed window to close it.
echo =================================================================
echo.
python gesture_detector.py
if %errorlevel% neq 0 (
    echo.
    echo Application exited with an error code.
)
echo.
echo Press any key to exit this window...
pause >nul
