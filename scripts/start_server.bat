@echo off
REM Start HTTPS Web / API server. Override interpreter with CIG_PYTHON if needed.
cd /d "%~dp0.."
set "PYTHONEXE="
if defined CIG_PYTHON set "PYTHONEXE=%CIG_PYTHON%"
if not defined PYTHONEXE if exist "D:\develop\conda_envs\CVENV\python.exe" set "PYTHONEXE=D:\develop\conda_envs\CVENV\python.exe"
if not defined PYTHONEXE set "PYTHONEXE=python"
"%PYTHONEXE%" web_app.py %*
pause
