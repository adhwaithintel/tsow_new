@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating project virtual environment...
    py -3 -m venv .venv
    if errorlevel 1 goto :error
    echo Installing dependencies...
    .venv\Scripts\python.exe -m pip install --upgrade pip
    if errorlevel 1 goto :error
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 goto :error
)
.venv\Scripts\python.exe -m streamlit run app.py
if errorlevel 1 goto :error
exit /b 0
:error
echo.
echo Startup failed. Check the error above.
pause
exit /b 1
