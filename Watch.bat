@echo off
title Watch
cd /d "%~dp0"
set "V=.venv"
if exist "..\ascii-flower\desktop\.venv\ready.txt" set "V=..\ascii-flower\desktop\.venv"
if exist "%V%\ready.txt" goto run

echo First time only: getting three small packages. This needs the internet.
echo.
set "PY="
py -3 -c "import sys" >nul 2>nul && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>nul && set "PY=python"
if not defined PY for /d %%D in ("%LocalAppData%\Programs\Python\Python3*" "%ProgramFiles%\Python3*") do if exist "%%D\python.exe" set PY="%%D\python.exe"
if not defined PY goto nopython
%PY% -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check numpy glfw PyOpenGL || goto failed
echo ok> ".venv\ready.txt"

:run
if exist "%V%\sound.txt" goto go
echo One more small package, for the sound...
"%V%\Scripts\python.exe" -m pip install --disable-pip-version-check sounddevice && echo ok> "%V%\sound.txt"
:go
start "" "%V%\Scripts\pythonw.exe" watch.py
exit /b

:nopython
echo Python was not found. Install it from https://www.python.org/downloads/
echo Tick "Add python.exe to PATH" in the installer, then run this again.
pause
exit /b 1

:failed
echo.
echo Setup did not finish. The message above says why.
pause
exit /b 1
