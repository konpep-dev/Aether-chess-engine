@echo off
setlocal
cd /d "%~dp0"

if not exist train_gui.exe call build.bat
if errorlevel 1 exit /b 1

start "" train_gui.exe