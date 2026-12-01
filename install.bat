@echo off
setlocal
cd /d "%~dp0"
echo Building JXAI Studio for Windows 11 with the Windows 11 SDK and WinUI 3...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build_windows.ps1"
if errorlevel 1 exit /b 1
call "%~dp0run_studio.bat"
exit /b %errorlevel%
