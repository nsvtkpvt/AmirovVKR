@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONHOME="
set "PYTHONPATH="
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "VENV_PY=.venv\Scripts\python.exe"
set "CHECK=import sys,struct,tkinter; sys.exit(0 if sys.version_info[:2]==(3,13) and struct.calcsize('P')==8 else 1)"

if not exist "requirements.txt" goto incomplete
if not exist "requirements-checks.txt" goto incomplete
if exist ".venv" goto verify
echo [1/4] Создание окружения Python 3.13...
set "PY=python"
python -c "%CHECK%" >nul 2>&1 && goto create
set "PY=py -3.13"
py -3.13 -c "%CHECK%" >nul 2>&1 && goto create
if not exist "%LocalAppData%\Programs\Python\Python313\python.exe" goto missing
"%LocalAppData%\Programs\Python\Python313\python.exe" -c "%CHECK%" >nul 2>&1 || goto missing
"%LocalAppData%\Programs\Python\Python313\python.exe" -m venv .venv || goto failed
goto verify

:create
%PY% -m venv .venv || goto failed

:verify
"%VENV_PY%" -c "%CHECK%" >nul 2>&1 || goto broken
echo [2/4] Установка библиотек для программы и проверки таблиц...
"%VENV_PY%" -m pip install -r requirements.txt -r requirements-checks.txt || goto failed
echo [3/4] Проверка библиотек...
"%VENV_PY%" -m pip check || goto failed
"%VENV_PY%" -c "import tkinter,torch,torchvision,cv2,numpy,pandas,matplotlib; from PIL import ImageTk; from pycocotools.cocoeval import COCOeval; from ultralytics import YOLO,RTDETR" || goto failed
echo.
echo [4/4] Установка данных и моделей...
"%VENV_PY%" -B modules\install_data.py || goto failed
echo Установка завершена. Команда запуска из папки программы
echo .\.venv\Scripts\python.exe main.py
popd
pause
exit /b 0

:missing
echo Установите Python 3.13 для Windows x64 с Tcl/Tk и добавьте Python в PATH.
goto failed
:broken
echo В папке .venv нет рабочего Python 3.13 x64 с Tkinter.
echo Закройте программу, переименуйте папку .venv и повторите установку.
goto failed
:incomplete
echo Поместите установщик в папку с requirements.txt и requirements-checks.txt.
:failed
echo Установка не завершена. См. сообщение выше.
popd
pause
exit /b 1
