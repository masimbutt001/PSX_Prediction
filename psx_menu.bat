@echo off
rem PSX menu for Windows: double-click this file, type a number and press Enter.
rem It must stay in the main project folder. Every option runs one `psx` command.
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "URL=http://127.0.0.1:8501"

where uv >nul 2>nul
if errorlevel 1 (
    echo The program "uv" was not found. Install it from https://docs.astral.sh/uv/
    echo and open this menu again.
    pause
    exit /b 1
)

:menu
title PSX menu
cls
echo.
echo   PSX menu
echo   ========
echo.
echo   Dashboard
echo     1   Open the dashboard
echo     2   Stop the dashboard
echo.
echo   Daily run
echo     3   Run the daily update now
echo     4   Show the last daily runs
echo.
echo   Stocks
echo     5   Forecast one stock
echo     6   Check past forecasts against real closes
echo     7   Rank all followed stocks
echo     8   Smart money scan of all stocks
echo     9   Paper trading results
echo    10   Coming dividends, meetings and new results
echo.
echo   Research
echo    11   Stocks that need new research
echo    12   Open research and video requests
echo.
echo   Other
echo    13   Health check
echo    14   Type any other psx command
echo     0   Close this menu
echo.
set "choice="
set /p "choice=  Type a number and press Enter: "
if not defined choice goto menu
set "choice=%choice:"=%"
if not defined choice goto menu
set "choice=%choice: =%"

if "%choice%"=="0" exit /b 0
if "%choice%"=="1" goto dashboard_open
if "%choice%"=="2" goto dashboard_stop
if "%choice%"=="3" goto daily_run
if "%choice%"=="4" set "args=schedule status" & goto run
if "%choice%"=="5" goto forecast
if "%choice%"=="6" set "args=predict audit" & goto run
if "%choice%"=="7" set "args=research rank" & goto run
if "%choice%"=="8" set "args=smartmoney scan --all" & goto run
if "%choice%"=="9" set "args=paper show" & goto run
if "%choice%"=="10" set "args=calendar show" & goto run
if "%choice%"=="11" set "args=research due" & goto run
if "%choice%"=="12" set "args=research requests" & goto run
if "%choice%"=="13" set "args=health check" & goto run
if "%choice%"=="14" goto other
echo.
echo   There is no option "%choice%".
goto back

:run
cls
uv run psx %args%
if errorlevel 1 (
    echo.
    echo   The command ended with an error. The reason is in the lines above.
)
goto back

:back
echo.
pause
goto menu

rem ---- Dashboard ----

:dashboard_open
call :dashboard_answers
if not errorlevel 1 (
    echo.
    echo   The dashboard is already running. Opening it in your browser.
    start "" "%URL%"
    goto back
)
echo.
echo   Starting the dashboard. This can take a minute.
if not exist data mkdir data
rem Without its own browser window: the menu opens the browser once the dashboard answers.
set "STREAMLIT_SERVER_HEADLESS=true"
start "PSX dashboard" /min cmd /c "uv run psx dashboard > data\dashboard.log 2>&1"
set "STREAMLIT_SERVER_HEADLESS="
set /a tries=0
:dashboard_wait
rem ping is the pause here: about one second per try
ping -n 2 127.0.0.1 >nul
call :dashboard_answers
if not errorlevel 1 goto dashboard_ready
set /a tries+=1
if %tries% lss 90 goto dashboard_wait
echo.
echo   The dashboard did not start. Its last messages:
echo.
type data\dashboard.log
goto back

:dashboard_ready
start "" "%URL%"
echo.
echo   The dashboard is open in your browser: %URL%
echo   It keeps running in the small "PSX dashboard" window, also when you close this menu.
goto back

:dashboard_stop
echo.
call :dashboard_answers
if errorlevel 1 (
    echo   The dashboard is not running.
    goto back
)
rem Only the process that listens on port 8501, so an update started from the dashboard goes on.
for /f "tokens=5" %%p in ('netstat -ano -p TCP ^| findstr /r /c:"127\.0\.0\.1:8501 .*0\.0\.0\.0:0 "') do taskkill /f /pid %%p >nul
ping -n 2 127.0.0.1 >nul
call :dashboard_answers
if errorlevel 1 (
    echo   The dashboard is stopped.
) else (
    echo   The dashboard could not be stopped. Close its window by hand.
)
goto back

:dashboard_answers
curl --silent --fail --noproxy "*" --max-time 3 --output nul "%URL%/_stcore/health"
exit /b %errorlevel%

rem ---- Options that ask something first ----

:daily_run
echo.
echo   This gets prices, news and economic figures, then makes new forecasts.
echo   It asks the PSX sites slowly on purpose, so it takes several minutes.
set "sure="
set /p "sure=  Start now? (Y/N): "
if not defined sure goto menu
set "sure=%sure:"=%"
if /i not "%sure:~0,1%"=="y" goto menu
set "args=schedule run-daily --continue-on-error"
goto run

:forecast
echo.
set "symbol="
set /p "symbol=  Stock symbol, for example OGDC: "
if not defined symbol goto menu
set "symbol=%symbol:"=%"
set args=predict --symbol "%symbol%"
goto run

:other
echo.
echo   Type the command without "uv run psx", for example: quant oil
echo   Press Enter alone to see all commands.
set "args="
set /p "args=  psx "
if not defined args set "args=--help"
goto run
