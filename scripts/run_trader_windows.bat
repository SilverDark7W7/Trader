@echo off
setlocal
cd /d "%~dp0\.."
uv run trader ui %*
if errorlevel 1 (
    echo.
    echo Trader termino con un error. Revisa data\logs\trader.log
    pause
)
endlocal
