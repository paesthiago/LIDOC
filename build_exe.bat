@echo off
REM Builds dist\LIDOC\LIDOC.exe (needs Python 3.11+ on THIS computer only;
REM the resulting folder runs on computers without Python).
setlocal
cd /d "%~dp0"

set "PY="
where py >nul 2>&1 && set "PY=py -3"
if not defined PY where python >nul 2>&1 && set "PY=python"
if not defined PY (
    echo Python 3.11+ was not found. Install it from https://www.python.org/downloads/
    pause & exit /b 1
)

if not exist ".build-venv\Scripts\python.exe" (
    echo Creating build environment...
    %PY% -m venv .build-venv || (pause & exit /b 1)
)
call ".build-venv\Scripts\activate.bat"
python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt pyinstaller==6.11.1 || (pause & exit /b 1)

python build_exe.py || (echo Build failed. & pause & exit /b 1)
echo.
echo Done: dist\LIDOC\LIDOC.exe   (copy the whole dist\LIDOC folder)
pause
