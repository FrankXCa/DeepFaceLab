@echo off
setlocal DisableDelayedExpansion
if not "%~1"=="" goto command

pushd "%~dp0" || exit /b 1
if exist "runtime\active-runtime.txt" goto menu

echo   DeepFaceLab - First setup
echo.
echo   Setup downloads Python, Torch and missing video tools for this folder.
echo   1  NVIDIA GPU ^(CUDA^)
echo   2  CPU only
echo   0  Exit
"%SystemRoot%\System32\choice.exe" /C 120 /N /M "Choose a runtime [1, 2, 0]: "
if errorlevel 3 goto cancel
if errorlevel 2 goto cpu
if not errorlevel 1 goto cancel
call "launchers\dfl-setup-runtime.bat" cuda-gui --activate
goto installed

:cpu
call "launchers\dfl-setup-runtime.bat" cpu-gui --activate

:installed
if errorlevel 1 goto finish

:menu
call "launchers\dfl.bat" --menu
:finish
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" pause
exit /b %rc%

:cancel
popd
exit /b 0

:command
"%~dp0launchers\dfl.bat" %*
