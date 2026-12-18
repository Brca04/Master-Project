#!/usr/bin/env bash
# ==========================================================================
#  start_mac.sh  -  DINOv2 SVM on frozen features (M5 Mac)
#
#  First start: creates a virtual environment in .venv and installs PyTorch
#  (with Apple-GPU / mps support) and the other packages. Later starts go
#  straight to the menu.
#  Run:  bash start_mac.sh     (or: chmod +x start_mac.sh && ./start_mac.sh)
# ==========================================================================
set -e
cd "$(dirname "$0")"

# ---- 1. Python ----------------------------------------------------------------
if ! command -v python3 >/dev/null 2>&1; then
    echo "python3 not found. Install it with:  brew install python   (or from python.org)"
    exit 1
fi

# ---- 2. virtual environment + packages (first start only) ---------------------
if [ ! -x ".venv/bin/python" ]; then
    echo "Creating virtual environment in .venv ..."
    python3 -m venv .venv
fi
# Activate the venv by PATH (not "source activate", which stores the absolute
# folder path and breaks when the project folder is moved).
export VIRTUAL_ENV="$PWD/.venv"
export PATH="$PWD/.venv/bin:$PATH"

if [ ! -f ".venv/installed.ok" ]; then
    echo "Installing PyTorch + packages (a few minutes) ..."
    python -m pip install --upgrade pip
    python -m pip install torch torchvision
    python -m pip install -r requirements.txt
    touch .venv/installed.ok
fi

python -c "import torch; print('PyTorch', torch.__version__, '| Apple GPU (mps):', 'yes' if torch.backends.mps.is_available() else 'NO - will use CPU')"

# ---- 3. menu ----------------------------------------------------------------
DATASETS="imagenette cifar10 cifar100 imagenet30"
while true; do
    echo
    echo "======================= DINOv2 SVM ======================="
    echo "  1  Smoke test        - fake data, about 1 min, run this first"
    echo "  2  Single dataset    - choose dataset, model, options"
    echo "  3  All datasets      - linear SVM, ViT-B (imagenet30 skipped if missing)"
    echo "  4  Jupyter notebook  - opens svm_dinov2.ipynb"
    echo "  5  Show results      - results/summary_svm.csv"
    echo "  0  Exit"
    echo "=========================================================="
    read -r -p "Choose: " CHOICE
    case "$CHOICE" in
        1) python svm_dinov2.py --smoke-test || true ;;
        2)
            echo "Datasets: $DATASETS"
            read -r -p "Dataset [cifar10]: " DS;          DS=${DS:-cifar10}
            read -r -p "Model vits14/vitb14 [vitb14]: " M; M=${M:-vitb14}
            read -r -p "Head input cls / cls+avg [cls]: " H; H=${H:-cls}
            read -r -p "Also RBF SVM on a 10k subset? y/N: " R
            EXTRA=""
            if [ "$R" = "y" ] || [ "$R" = "Y" ]; then EXTRA="--rbf"; fi
            python svm_dinov2.py --dataset "$DS" --model "$M" --head-input "$H" $EXTRA || true
            ;;
        3)
            for DS in $DATASETS; do
                if [ "$DS" = "imagenet30" ] && [ ! -d data/imagenet-30 ]; then
                    echo "skipping imagenet30 (data/imagenet-30 not found)"; continue
                fi
                echo "=== $DS ==="
                python svm_dinov2.py --dataset "$DS" --model vitb14 || true
            done
            ;;
        4) python -m jupyter notebook svm_dinov2.ipynb || true ;;
        5)
            if [ -f results/summary_svm.csv ]; then
                python -c "import pandas as pd; df=pd.read_csv('results/summary_svm.csv'); print(df[['method','dataset','model','head_input','seed','test_top1','C','fit_time_min']].to_string(index=False))"
            else
                echo "No results yet."
            fi
            ;;
        0) exit 0 ;;
        *) ;;
    esac
done
