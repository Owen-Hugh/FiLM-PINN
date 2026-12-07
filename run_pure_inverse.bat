@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=E:\Anaconda3\envs\pytorch111\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -B -u inverse_comparison.py --tag pure_strong --default-tag pure_pinn --film-refinement strong
exit /b %errorlevel%
