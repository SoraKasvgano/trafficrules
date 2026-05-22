@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"

set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=.venv\Scripts\python.exe"
if exist ".venv-cu\Scripts\python.exe" set "PYTHON_EXE=.venv-cu\Scripts\python.exe"

set "OUTPUT=%~1"
if "%OUTPUT%"=="" set "OUTPUT=runs\deploy\trafficrules_rk3588.zip"

set "PACKAGE_NAME=%~2"
if "%PACKAGE_NAME%"=="" set "PACKAGE_NAME=trafficrules_rk3588"

set "DEPLOY_CONFIG=%~3"
if "%DEPLOY_CONFIG%"=="" set "DEPLOY_CONFIG=configs\default.json"

set "DEPLOY_CATALOG=%~4"
if "%DEPLOY_CATALOG%"=="" set "DEPLOY_CATALOG=data\violation_codes.json"

set "PYTHONPATH=src"

echo [trafficrules] Building deployment package...
echo Python: %PYTHON_EXE%
echo Output: %OUTPUT%
echo Config: %DEPLOY_CONFIG%
echo Catalog: %DEPLOY_CATALOG%
echo.

"%PYTHON_EXE%" -m trafficrules.cli deploy package ^
  --output "%OUTPUT%" ^
  --target rk3588 ^
  --name "%PACKAGE_NAME%" ^
  --deploy-config "%DEPLOY_CONFIG%" ^
  --deploy-catalog "%DEPLOY_CATALOG%"

if errorlevel 1 (
  echo.
  echo [trafficrules] Build failed.
  exit /b 1
)

echo.
echo [trafficrules] Build complete: %OUTPUT%
echo Copy only this zip to RK3588/Armbian, unzip it, then run:
echo   bash install_and_start.sh

endlocal
