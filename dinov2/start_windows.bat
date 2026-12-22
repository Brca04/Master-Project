@echo off
REM ==========================================================================
REM  start_windows.bat  -  DINOv2 fine-tuning on the RTX 5070 (Windows)
REM
REM  First start: creates a virtual environment in .venv, installs PyTorch
REM  for CUDA 12.8 (needed by the RTX 5070) and the other packages, checks
REM  the GPU. Later starts skip the install and go straight to the menu.
REM  Double-click it, or run it from a terminal in this folder.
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
    echo Installing PyTorch for CUDA 12.8 - about 3 GB, takes a few minutes ...
    python -m pip install --upgrade pip || goto :fail
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :fail
    python -m pip install -r requirements.txt || goto :fail
    echo ok> ".venv\installed.ok"
)

REM ---- 3. GPU check -------------------------------------------------------
python -c "import torch; ok=torch.cuda.is_available(); print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if ok else 'NOT FOUND'); exit(0 if ok else 1)"
if errorlevel 1 (
    echo.
    echo No CUDA GPU visible to PyTorch. Update the NVIDIA driver to R570 or newer, then
    echo delete the .venv folder and start this file again to reinstall.
    pause
    exit /b 1
)

REM ---- 4. menu -------------------------------------------------------------
REM ---- unpack ImageNet-30 if its archive was saved into data\ (no-op otherwise) ----
python prepare_imagenet30.py

:menu
echo.
echo ===================== DINOv2 fine-tuning =====================
echo   1  Smoke test        - fake data, about 1 min, run this first
echo   2  Single run        - choose dataset, model, epochs, seed
echo   3  Run a batch       - about 1.5 h each, finished runs are skipped:
echo         1 = ImageNet-30 x3          2 = Imagenette x3 + CIFAR-10 seeds 0,1
echo         3 = CIFAR-10 s2 + CIFAR-100 s0   4 = CIFAR-100 seeds 1,2
echo   4  Jupyter notebook  - opens finetune_dinov2.ipynb
echo   5  Show results      - results\summary.csv
echo   6  Comparison table  - all methods, yours + partner's: results\final_table.md
echo   7  SVM               - frozen features + SVM, all datasets or one
echo   0  Exit
echo ==============================================================
set "CHOICE="
set /p CHOICE=Choose:
if "%CHOICE%"=="1" goto :smoke
if "%CHOICE%"=="2" goto :single
if "%CHOICE%"=="3" goto :all
if "%CHOICE%"=="4" goto :jupyter
if "%CHOICE%"=="5" goto :results
if "%CHOICE%"=="6" goto :table
if "%CHOICE%"=="7" goto :svm
if "%CHOICE%"=="0" exit /b 0
goto :menu

:smoke
python finetune_dinov2.py --smoke-test
goto :menu

:single
set "DS=imagenette"
set "MODEL=vitb14"
set "EP=10"
set "SEED=0"
echo Datasets: imagenette, cifar10, cifar100, imagenet30
set /p DS=Dataset [imagenette]:
echo Models: vits14 = fast, vitb14 = main runs
set /p MODEL=Model [vitb14]:
set /p EP=Epochs [10]:
set /p SEED=Seed [0]:
python finetune_dinov2.py --dataset %DS% --model %MODEL% --epochs %EP% --seed %SEED%
goto :menu

:all
set "BATCH=1"
set /p BATCH=Batch 1, 2, 3, 4 or all [1]: 
powershell -NoProfile -ExecutionPolicy Bypass -File run_all.ps1 -Batch %BATCH%
goto :menu

:jupyter
python -m jupyter notebook finetune_dinov2.ipynb
goto :menu

:results
if exist "results\summary.csv" (
    python -c "import pandas as pd; df=pd.read_csv(r'results\summary.csv'); print(df[['dataset','model','seed','epochs','test_top1','test_top5','train_time_min','peak_vram_gb']].to_string(index=False)); print(); print(df.groupby(['model','dataset'])['test_top1'].agg(['mean','std','count']).round(4))"
) else (
    echo No results yet.
)
goto :menu

:svm
set "DS=all"
set /p DS=Dataset imagenette, cifar10, cifar100, imagenet30 or all [all]: 
powershell -NoProfile -ExecutionPolicy Bypass -File run_svm.ps1 -Dataset %DS%
goto :menu

:table
python collect_results.py
goto :menu

:fail
echo.
echo Setup failed - see the error above.
pause
exit /b 1
