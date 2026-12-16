@echo off
setlocal
cd /d "%~dp0"
set POLARS_MAX_THREADS=4
if not exist reports mkdir reports
".venv\Scripts\python.exe" eda.py > reports\eda.log 2>&1
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" contacts.py > reports\contacts.log 2>&1
exit /b %errorlevel%
