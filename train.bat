@echo off
setlocal
cd /d "%~dp0"

if not exist train_nn.exe (
  echo [Aether 1.0 Flash] Building trainer first...
  g++ -O3 -std=c++17 -Wall -Wextra -static -static-libgcc -static-libstdc++ -o train_nn.exe train_nn.cpp
  if errorlevel 1 exit /b 1
)

set GAMES=%~1
if "%GAMES%"=="" set GAMES=2000
set PLIES=%~2
if "%PLIES%"=="" set PLIES=100
set EPOCHS=%~3
if "%EPOCHS%"=="" set EPOCHS=14

echo [Aether 1.0 Flash] Training AetherNet MLP: games=%GAMES% plies=%PLIES% epochs=%EPOCHS%
train_nn.exe %GAMES% %PLIES% %EPOCHS%
if errorlevel 1 (
  echo [Aether 1.0 Flash] Training FAILED.
  exit /b 1
)

echo [Aether 1.0 Flash] Rebuilding engine and GUI with new weights...
call build.bat
if errorlevel 1 exit /b 1

echo [Aether 1.0 Flash] Running self-play matches to collect data...
if not exist data mkdir data
selfplay.exe 20 120 80
if errorlevel 1 exit /b 1

echo [Aether 1.0 Flash] Regenerating report (training + self-play data)...
python plot_training.py %GAMES% %PLIES% %EPOCHS%
if errorlevel 1 exit /b 1

echo [Aether 1.0 Flash] Done. Weights: aether_nn_weights.hpp  Plots: plots\  HTML: aether_report.html  Data: data\
exit /b 0
