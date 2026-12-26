@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo [Aether 1.0 Flash] EXPERT TRAINING CYCLE
echo Iterative self-play + retraining loop
echo ==========================================

set ITERATIONS=%~1
if "%ITERATIONS%"=="" set ITERATIONS=5

set GAMES_PER_ITER=2000
set PLIES=100
set EPOCHS=12

for /L %%i in (1,1,%ITERATIONS%) do (
    echo.
    echo [Iteration %%i/%ITERATIONS%]

    echo Step 1: Train NN on distilled classical data...
    call train.bat %GAMES_PER_ITER% %PLIES% %EPOCHS%
    if errorlevel 1 goto :fail

    echo Step 2: Self-play data collection with current network...
    selfplay.exe 20 120 80
    if errorlevel 1 goto :fail

    echo Step 3: Regenerate report + plots (includes self-play data)...
    python plot_training.py %GAMES_PER_ITER% %PLIES% %EPOCHS%
    if errorlevel 1 goto :fail

    echo [Iteration %%i/%ITERATIONS%] complete.
)

echo.
echo [Aether 1.0 Flash] Expert cycle finished.
echo Check aether_report.html for final metrics.
echo NOTE: For true 2000+ Elo you need search-based labels (depth 8-12).
goto :done

:fail
echo [Aether 1.0 Flash] Cycle FAILED at iteration.
exit /b 1

:done
endlocal