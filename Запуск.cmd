@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" goto missing
".venv\Scripts\python.exe" main.py || goto failed
popd
exit /b 0

:missing
echo Сначала выполните «Установка.cmd» из распакованной папки.
:failed
popd
pause
exit /b 1
