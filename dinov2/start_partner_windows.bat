@echo off
REM ==========================================================================
REM  start_partner_windows.bat  -  PARTNER'S PART: linear probe + kNN (Windows)
REM
REM  First start: creates .venv and installs PyTorch (CUDA build if an NVIDIA GPU
REM  is found, otherwise the CPU build) and the other packages.
REM  Later starts go straight to the menu. Double-click it.
REM  (The fine-tuning part has its own file: start_windows.bat.)
REM ==========================================================================
setlocal
cd /d "%~dp0"

REM ---- 1. find Python ------------------------------------------------------
where py >nul 2>nul
if %errorlevel%==0 (set "PY=py -3") else (set "PY=python")
%PY% --version >nul 2>nul
if errorlevel 1 (
    echo Python not found. Install Python 3.10-3.12 from python.org and tick "Add python.exe to PATH".
    pause
    exit /b 1
)

REM ---- 2. virtual environment + packages (first start only) ----------------
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv ...
    %PY% -m venv .venv || goto :fail
)
REM Activate the venv by PATH, not activate.bat: activate.bat stores the absolute
REM folder path, so it breaks when the project folder is moved or renamed.
set "VIRTUAL_ENV=%~dp0.venv"
set "PATH=%~dp0.venv\Scripts;%PATH%"

if not exist ".venv\installed.ok" (
    python -m pip install --upgrade pip || goto :fail
    where nvidia-smi >nul 2>nul
    if errorlevel 1 (
        echo No NVIDIA GPU found - installing the CPU version of PyTorch.
        echo Feature extraction will be slow, roughly 1-2 h per CIFAR dataset.
        python -m pip install torch torchvision || goto :fail
    ) else (
        echo NVIDIA GPU found - installing PyTorch for CUDA 12.8, about 3 GB ...
        python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :fail
    )
    python -m pip install -r requirements.txt || goto :fail
    echo ok> ".venv\installed.ok"
)

python -c "import torch; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none - CPU only')"

REM ---- 3. menu -------------------------------------------------------------
REM ---- unpack ImageNet-30 if its archive was saved into data\ (no-op otherwise) ----
python prepare_imagenet30.py

:menu
echo.
echo ================ DINOv2 linear probe + kNN ================
echo   1  Smoke test        - fake data, about 1 min, run this first
echo   2  One dataset       - imagenette, cifar10, cifar100 or imagenet30
echo   3  All datasets      - features + probe + kNN, CLS and CLS+avg, 3 seeds
echo   4  Jupyter notebook  - opens probe_knn_dinov2.ipynb
echo   5  Show results      - comparison table of all methods
echo   0  Exit
echo ===========================================================
set "CHOICE="
set /p CHOICE=Choose:
if "%CHOICE%"=="1" goto :smoke
if "%CHOICE%"=="2" goto :one
if "%CHOICE%"=="3" goto :all
if "%CHOICE%"=="4" goto :jupyter
if "%CHOICE%"=="5" goto :results
if "%CHOICE%"=="0" exit /b 0
goto :menu

:smoke
python probe_knn_dinov2.py --smoke-test
goto :menu

:one
set "DS=imagenette"
set /p DS=Dataset [imagenette]:
powershell -NoProfile -ExecutionPolicy Bypass -File run_partner.ps1 -Dataset %DS%
goto :menu

:all
powershell -NoProfile -ExecutionPolicy Bypass -File run_partner.ps1
goto :menu

:jupyter
python -m jupyter notebook probe_knn_dinov2.ipynb
goto :menu

:results
python collect_results.py
goto :menu

:fail
echo.
echo Setup failed - see the error above.
pause
exit /b 1
