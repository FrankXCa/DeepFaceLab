@echo off
setlocal DisableDelayedExpansion
if not "%~1"=="" goto command

pushd "%~dp0" || exit /b 1
call "launchers\dfl.bat" --menu
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" pause
exit /b %rc%

:command
"%~dp0launchers\dfl.bat" %*
