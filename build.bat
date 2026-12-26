@echo off
setlocal
cd /d "%~dp0"

set CXX=g++
set FLAGS=-O3 -std=c++17 -Wall -Wextra -DNDEBUG -march=native -flto -static -static-libgcc -static-libstdc++

echo [Aether 1.0 Flash] Building UCI engine (aether.exe)...
%CXX% %FLAGS% -o aether.exe aether.cpp
if errorlevel 1 goto :fail

echo [Aether 1.0 Flash] Building GUI (aether_gui.exe)...
%CXX% %FLAGS% -mwindows -DUNICODE -D_UNICODE -o aether_gui.exe aether_gui.cpp -lgdi32 -luser32
if errorlevel 1 goto :fail

echo [Aether 1.0 Flash] Building trainer (train_nn.exe)...
%CXX% %FLAGS% -o train_nn.exe train_nn.cpp
if errorlevel 1 goto :fail

echo [Aether 1.0 Flash] Building training GUI (train_gui.exe)...
%CXX% -O2 -std=c++17 -mwindows -DUNICODE -D_UNICODE -o train_gui.exe train_gui.cpp -lgdi32 -luser32
if errorlevel 1 goto :fail

echo [Aether 1.0 Flash] Building self-play collector (selfplay.exe)...
%CXX% %FLAGS% -o selfplay.exe selfplay.cpp
if errorlevel 1 goto :fail

echo [Aether 1.0 Flash] Build OK.
echo   aether.exe       - UCI engine (Aether 1.0 Flash)
echo   aether_gui.exe   - playable GUI with live search details
echo   train_nn.exe     - trainer (reads AETHER_NO_NN_HEADER core, writes weights + plots)
echo   train_gui.exe    - live training dashboard (config, metrics, log, self-play)
exit /b 0

:fail
echo [Aether 1.0 Flash] Build FAILED.
exit /b 1
