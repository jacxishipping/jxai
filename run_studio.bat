@echo off
setlocal
cd /d "%~dp0"
set "STUDIO="
if exist "%~dp0studio\Jxai.Studio.exe" set "STUDIO=%~dp0studio\Jxai.Studio.exe"
if not defined STUDIO if exist "%~dp0build\windows-x64\studio\Jxai.Studio.exe" set "STUDIO=%~dp0build\windows-x64\studio\Jxai.Studio.exe"
if not defined STUDIO (
    echo [ERROR] Native Windows 11 Studio is not built.
    echo Run: powershell -NoProfile -File scripts\build_windows.ps1
    echo Or download and extract the complete Windows 11 release zip.
    exit /b 1
)
powershell -NoProfile -Command "if ([Environment]::OSVersion.Version.Build -lt 22000) { exit 1 }"
if errorlevel 1 (
    echo [ERROR] JXAI Studio requires Windows 11 build 22000 or newer, x64.
    exit /b 1
)
start "" "%STUDIO%" %*
exit /b 0
