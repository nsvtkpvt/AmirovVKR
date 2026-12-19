@echo off
setlocal DisableDelayedExpansion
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
if not exist "modules\install_data.py" goto incomplete
if not exist "main.py" goto incomplete
if exist ".venv" goto verify
echo [1/4] Проверка Python 3.13...
set "PY=%LocalAppData%\Programs\Python\Python313\python.exe"
if exist "%PY%" "%PY%" -c "%CHECK%" >nul 2>&1 && goto create
py -3.13 -c "%CHECK%" >nul 2>&1 && goto launcher
python -c "%CHECK%" >nul 2>&1 && goto system
if exist "%PY%" goto missing

echo Для программы нужен Python 3.13 x64 с поддержкой Tcl/Tk.
where winget >nul 2>&1 || goto manual
choice /C 12 /M "Установить Python 3.13 через WinGet для текущего пользователя? 1 - да, 2 - нет"
if not "%errorlevel%"=="1" goto failed
winget install --id Python.Python.3.13 -e --source winget --scope user --architecture x64 || goto manual
"%PY%" -c "%CHECK%" || goto missing

:create
"%PY%" -m venv .venv || goto failed
goto verify

:launcher
py -3.13 -m venv .venv || goto failed
goto verify

:system
python -m venv .venv || goto failed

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
echo Установка завершена. Для запуска откройте «Запуск.cmd».
popd
pause
exit /b 0

:manual
echo Автоматическая установка через WinGet недоступна.
echo Установите Python 3.13 x64 с Tcl/Tk с https://www.python.org/downloads/windows/ и повторите запуск.
goto failed
:missing
echo Проверьте Python 3.13 x64. В установщике Python выберите Modify и включите Tcl/Tk и pip.
goto failed
:broken
echo В папке .venv нет рабочего Python 3.13 x64 с Tkinter.
echo Закройте программу, переименуйте папку .venv и повторите установку.
goto failed
:incomplete
echo Извлеките весь ZIP-архив и откройте «Установка.cmd» из распакованной папки.
:failed
echo Установка не завершена. См. сообщение выше.
popd
pause
exit /b 1
