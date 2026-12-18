# DINOv2: fine-tuning, SVM, linear probe, kNN

Part of the feature-extractor comparison project (ResNet50, MAE, CLIP, **DINOv2**).
This folder holds **both halves** of the DINOv2 part:

| Who | Methods | Start with |
|---|---|---|
| **Bruno** | full fine-tuning (RTX 5070), SVM (M5 Mac) | `start_windows.bat`, `start_mac.sh` |
| **Partner** | linear probe + kNN on frozen features | `start_partner_windows.bat` / `start_partner_mac.sh`, see **[PARTNER.md](PARTNER.md)** (in Croatian) |

Each method writes its own results file (`results/summary.csv`, `summary_svm.csv`, `summary_probe_knn.csv`), so pushing
to the same repo never conflicts. `python collect_results.py` merges them into one table (`results/final_table.md`).

| File | What it is |
|---|---|
| `finetune_dinov2.py` | Full fine-tuning, command-line script |
| `finetune_dinov2.ipynb` | Same code, step by step, with explanations and plots |
| `svm_dinov2.py` | Frozen features + linear (and optional RBF) SVM, command-line script |
| `svm_dinov2.ipynb` | Same, step by step (PCA plot of the features, C tuning curve, confusion matrix) |
| `start_windows.bat` | **Easiest start on the 5070:** double-click. Sets everything up the first time, then shows a menu |
| `start_mac.sh` | **Easiest start on the Mac:** `bash start_mac.sh`. Same idea, for the SVM |
| `probe_knn_dinov2.py` / `.ipynb` | **Partner:** linear probe + kNN on the cached frozen features |
| `start_partner_windows.bat` / `start_partner_mac.sh` / `run_partner.*` | **Partner:** start menus and the all-datasets runners |
| `collect_results.py` | Merges every method's results into `results/final_table.csv` / `.md` |
| `PARTNER.md` | Partner's instructions (in Croatian) |
| `run_all.sh` / `run_all.ps1` | Every dataset × 3 seeds in 4 batches of ~1.5 h (Linux / Windows) |
| `requirements.txt` | Python packages apart from PyTorch |

The notebooks are generated from the same code as the scripts, so the functions are identical.

---

## 0. Quick start

* **Windows / RTX 5070:** double-click `start_windows.bat`. The first time it creates `.venv`, installs PyTorch for CUDA 12.8 (~3 GB) and checks the GPU.
  Then it shows a menu: smoke test, single run, run everything, Jupyter, show results.
* **Mac:** `bash start_mac.sh`. Same setup, with a menu for the SVM.

To force a reinstall, delete the `.venv` folder. Sections 1–2 are the same setup done by hand.

## 1. Setup on the RTX 5070 machine

The RTX 5070 is a **Blackwell** GPU (compute capability 12.0). It needs **PyTorch ≥ 2.7 built for CUDA 12.8 or newer**;
older builds fail with `no kernel image is available` or `sm_120 is not compatible`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
# expected: NVIDIA GeForce RTX 5070 (12, 0)
```

A recent NVIDIA driver (R570 or newer) is required. `nvidia-smi` shows the version.

## 2. Setup on the Mac (SVM)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # the default macOS wheels include Apple-GPU (mps) support
pip install -r requirements.txt
```

## 3. Data

| Dataset | Train / test | How |
|---|---|---|
| CIFAR-10 | 50,000 / 10,000 | downloads automatically to `data/` |
| CIFAR-100 | 50,000 / 10,000 | downloads automatically |
| Imagenette (320 px) | 9,469 / 3,925 | downloads automatically (fast.ai, ~340 MB) |
| ImageNet-30 | ~39,000 / 3,000 | **manual**, see below |

**ImageNet-30:** download `imagenet_subset.tar.gz` from the link in the
[VIBE README, Data Preparation](https://github.com/ivansabolic/VIBE#%EF%B8%8F-datapreparation) (FER SharePoint), then:

```bash
mkdir -p data && cd data
tar -xzf imagenet_subset.tar.gz      # Windows 10+: tar works in PowerShell too
cd ..
```

The VIBE code reads it as `data/imagenet-30/train/<class>/…` and `data/imagenet-30/test/<class>/…`.
The scripts search `data/imagenet-30` (and the folders under it) for a folder that has both `train/` and `test/`.
If yours is somewhere else, pass `--imagenet30-root PATH`. If the extracted folder has a different name,
rename it to `imagenet-30` or use that flag.

The first model load downloads the DINOv2 code from GitHub and the weights (ViT-S ~85 MB, ViT-B ~350 MB) into `~/.cache/torch/hub`.

## 4. Run fine-tuning (5070)

```bash
# 1) pipeline check: fake data, random weights, 4 steps (~1 min). Do this first.
python finetune_dinov2.py --smoke-test

# 2) first real run: small dataset, measures speed. Compare its img/s with the estimates below.
python finetune_dinov2.py --dataset imagenette --model vitb14 --epochs 10

# 3) the rest
python finetune_dinov2.py --dataset cifar10  --model vitb14 --epochs 10 --seed 0
python finetune_dinov2.py --dataset cifar100 --model vitb14 --epochs 10 --seed 0
python finetune_dinov2.py --dataset imagenet30 --model vitb14 --epochs 10 --seed 0

# or everything, 3 seeds, in 4 batches of ~1.5 h (finished runs are skipped, so re-running resumes):
.\run_all.ps1 -Batch 1     # Windows   (then 2, 3, 4)
bash run_all.sh 1          # Linux
```

Batches use the speed measured on the RTX 5070 (~250 img/s for ViT-B):
Imagenette ~8 min/run, ImageNet-30 ~28 min/run, CIFAR ~37 min/run.

| Batch | Runs | Estimate |
|---|---|---|
| 1 | ImageNet-30 seeds 0, 1, 2 | ~1 h 25 min |
| 2 | Imagenette seeds 0, 1, 2 + CIFAR-10 seeds 0, 1 | ~1 h 35 min |
| 3 | CIFAR-10 seed 2 + CIFAR-100 seed 0 | ~1 h 15 min |
| 4 | CIFAR-100 seeds 1, 2 | ~1 h 15 min |

Useful options (`--help` lists them all):

| Option | Default | When to change it |
|---|---|---|
| `--model` | `vitb14` | `vits14` for fast experiments |
| `--batch-size` / `--accum-steps` | 64 / 1 | out of memory → `--batch-size 32 --accum-steps 2` (same effective batch) |
| `--grad-checkpointing` | off | still out of memory: less VRAM, ~30% slower |
| `--backbone-lr` / `--head-lr` | 2e-5 / 1e-3 | the main hyper-parameters to tune |
| `--layer-decay` | 0.75 | 1.0 = no layer-wise LR decay (good ablation for the report) |
| `--val-fraction` | 0 | `0.1` while tuning: holds out 10% of train as validation |
| `--head-input` | `cls` | `cls+avg` = CLS ⊕ mean patch token (the DINOv2 paper's linear-eval setup) |
| `--compile` | off | Linux only: `torch.compile`, often 10–30% faster |
| `--max-steps-per-epoch N` | – | quick timing tests |
| `--save-checkpoint` | off | keeps the weights (~350 MB per ViT-B run) |
| `--skip-if-done` | off | skip if `results/summary.csv` already has this run (the batch scripts use it) |

**Outputs**

* `runs/<run>/config.json`, `history.csv` (per-epoch loss and accuracy), `results.json`
* `results/summary.csv`: one line per run (test top-1/top-5, train time, img/s, peak VRAM, hyper-parameters)

**Measured speed on the RTX 5070 (ViT-B/14, bf16, batch 64, Imagenette):** ~250 img/s →
Imagenette ~0.75 min/epoch, CIFAR ~3.5 min/epoch (estimate). If you get much less than ~200 img/s, the GPU is waiting
for data: check that GPU utilisation in `nvidia-smi` is low, then raise `--num-workers`.

**Windows notes:** the scripts work with DataLoader workers (they have the required `if __name__ == "__main__"` guard).
In Jupyter on Windows the notebook defaults to `num_workers=0`. That is fine for CIFAR (the upscaling happens on the GPU),
but slower for Imagenette/ImageNet-30. For those, the `.py` script is faster.

## 5. Run the SVM (Mac)

```bash
python svm_dinov2.py --smoke-test
python svm_dinov2.py --dataset imagenette --model vitb14
python svm_dinov2.py --dataset cifar10    --model vitb14
python svm_dinov2.py --dataset cifar100   --model vitb14
python svm_dinov2.py --dataset imagenet30 --model vitb14
python svm_dinov2.py --dataset cifar10 --rbf          # + RBF-kernel SVM on a 10k subset
```

* Features are extracted once and cached in `features/<dataset>_<model>_<split>.npz`. Later runs (other C values, `cls+avg`, RBF) take seconds to minutes.
* C is chosen from `--C-grid` (default 0.01 0.1 1 10) on a 10% validation split of the training features. The SVM is then refit on all training data and tested once.
* Results go to `results/summary_svm.csv` and `runs/svm_*.json`.

### Sharing features with your partner

Each `.npz` contains `cls` [N, D], `patch_mean` [N, D] and `labels` [N] (float32/int64), computed with the deterministic test
transforms: CIFAR upscaled 32→224 (bicubic); the others resized to 256 and centre-cropped to 224; ImageNet normalisation.
If your partner uses these files for the linear probe and kNN, all three frozen-feature methods see identical features,
which makes the comparison clean.

## 6. What to report (for the PDF)

* Test top-1 per dataset: mean ± std over seeds (`summary.csv` → the last cell of the fine-tuning notebook prints this)
* Cost: training time, img/s, peak VRAM for fine-tuning vs. seconds for the SVM
* Interesting ablations if there's time: `--layer-decay 1.0` (no LLRD), `--head-input cls+avg`, `vits14` vs `vitb14`,
  `--registers`, linear vs RBF SVM
* Discussion points: why the frozen DINOv2 features are already strong (self-supervised pretraining on 142M curated images);
  how much fine-tuning gains on each dataset (likely little on Imagenette/ImageNet-30, which overlap with ImageNet classes,
  and more on low-resolution CIFAR); validation vs. test (why we never choose epochs or C by test accuracy)

## 7. Offline / no GitHub access

Set `DINOV2_REPO` to a local clone of https://github.com/facebookresearch/dinov2 and the scripts load the model code from there:

```bash
git clone https://github.com/facebookresearch/dinov2 ~/dinov2
export DINOV2_REPO=~/dinov2          # PowerShell: $env:DINOV2_REPO="$HOME\dinov2"
```
