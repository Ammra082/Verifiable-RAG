@echo off
title Verifiable RAG
color 0A
echo.
echo  ============================================
echo     Verifiable RAG - Launching...
echo  ============================================
echo.

set ROOT=%~dp0

:: Check venv exists
if not exist "%ROOT%venv\Scripts\uvicorn.exe" (
    echo  [ERROR] Virtual environment not found.
    echo  Please run:  python -m venv venv
    echo  Then:        venv\Scripts\pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

:: Kill any leftover processes on our ports (clean restart)
echo  [0/2] Clearing ports 8000 and 8501...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000 " 2^>nul') do (
    taskkill /F /PID %%a >nul 2>&1
)
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8501 " 2^>nul') do (
    taskkill /F /PID %%a >nul 2>&1
)
timeout /t 1 /nobreak >nul

:: Start Backend in its own window (stays open on error so you can read it)
echo  [1/2] Starting Backend (FastAPI on :8000)...
start "Verifiable RAG — Backend" cmd /k "cd /d "%ROOT%backend" && "%ROOT%venv\Scripts\uvicorn.exe" app.main:app --reload --port 8000 & echo. & echo [Backend stopped - press any key to close] & pause"

:: Wait for backend to be ready (poll health endpoint)
echo  Waiting for backend...
set /a tries=0
:WAIT_BACKEND
timeout /t 2 /nobreak >nul
set /a tries+=1
"%ROOT%venv\Scripts\python.exe" -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)" >nul 2>&1
if %errorlevel%==0 goto BACKEND_READY
if %tries% lss 15 goto WAIT_BACKEND
echo  [WARNING] Backend health check timed out - starting frontend anyway...
goto START_FRONTEND

:BACKEND_READY
echo  [OK] Backend is healthy.

:START_FRONTEND
:: Start Frontend in its own window
echo  [2/2] Starting Frontend (Streamlit on :8501)...
start "Verifiable RAG — Frontend" cmd /k "cd /d "%ROOT%frontend" && "%ROOT%venv\Scripts\streamlit.exe" run app.py --server.port 8501 & echo. & echo [Frontend stopped - press any key to close] & pause"

timeout /t 3 /nobreak >nul

echo.
echo  ============================================
echo     Verifiable RAG is RUNNING
echo  ============================================
echo.
echo    App       ^>  http://localhost:8501
echo    API Docs  ^>  http://localhost:8000/docs
echo    Health    ^>  http://localhost:8000/health
echo.
echo  Opening browser...
start http://localhost:8501
echo.
echo  To STOP: Close the Backend and Frontend windows.
echo  To RESTART: Run start.bat again (auto-clears ports).
echo.
pause
