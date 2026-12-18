#!/usr/bin/env bash
# ==========================================================================
#  start_partner_mac.sh  -  PARTNER'S PART: linear probe + kNN (macOS / Linux)
#
#  First start: creates .venv and installs PyTorch and the other packages.
#  Later starts go straight to the menu.     Run:  bash start_partner_mac.sh
# ==========================================================================
set -e
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    echo "python3 not found. Install it with:  brew install python   (or from python.org)"
    exit 1
fi
if [ ! -x ".venv/bin/python" ]; then
    echo "Creating virtual environment in .venv ..."
    python3 -m venv .venv
fi
# Activate the venv by PATH (not "source activate", which stores the absolute
# folder path and breaks when the project folder is moved).
export VIRTUAL_ENV="$PWD/.venv"
export PATH="$PWD/.venv/bin:$PATH"
if [ ! -f ".venv/installed.ok" ]; then
    python -m pip install --upgrade pip
    if command -v nvidia-smi >/dev/null 2>&1; then
        python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    else
        python -m pip install torch torchvision        # macOS wheels include Apple-GPU (mps) support
    fi
    python -m pip install -r requirements.txt
    touch .venv/installed.ok
fi
python -c "import torch; d='cuda: '+torch.cuda.get_device_name(0) if torch.cuda.is_available() else ('Apple GPU (mps)' if torch.backends.mps.is_available() else 'CPU only'); print('PyTorch', torch.__version__, '|', d)"

while true; do
    echo
    echo "================ DINOv2 linear probe + kNN ================"
    echo "  1  Smoke test        - fake data, about 1 min, run this first"
    echo "  2  One dataset       - imagenette, cifar10, cifar100 or imagenet30"
    echo "  3  All datasets      - features + probe + kNN, CLS and CLS+avg, 3 seeds"
    echo "  4  Jupyter notebook  - opens probe_knn_dinov2.ipynb"
    echo "  5  Show results      - comparison table of all methods"
    echo "  0  Exit"
    echo "==========================================================="
    read -r -p "Choose: " CHOICE
    case "$CHOICE" in
        1) python probe_knn_dinov2.py --smoke-test || true ;;
        2) read -r -p "Dataset [imagenette]: " DS; bash run_partner.sh "${DS:-imagenette}" || true ;;
        3) bash run_partner.sh || true ;;
        4) python -m jupyter notebook probe_knn_dinov2.ipynb || true ;;
        5) python collect_results.py || true ;;
        0) exit 0 ;;
        *) ;;
    esac
done
