@echo off
REM Double-click to add new or changed books to the search index.
title Updating book library index
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist "venv\Scripts\activate.bat" (
  echo Can't find the virtual environment at %~dp0venv
  echo Follow the setup steps in README.md first.
  pause
  exit /b 1
)
call "venv\Scripts\activate.bat"
python index.py %*
echo.
pause
