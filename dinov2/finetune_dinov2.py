"""
finetune_dinov2.py -- full fine-tuning of a pretrained DINOv2 backbone for image classification.

What this script does
---------------------
1. Loads a DINOv2 Vision Transformer (ViT) that Meta pretrained with self-supervision
   (no labels) on 142M curated images (the LVD-142M dataset).
2. Puts a new, randomly initialised linear classification head on top.
3. Trains the WHOLE network (backbone + head) on one of the project datasets:
   CIFAR-10, CIFAR-100, Imagenette or ImageNet-30.
4. Logs accuracy per epoch, training time, throughput and peak GPU memory, and
   appends one line per run to results/summary.csv so the final comparison table
   (fine-tuning vs. linear probe vs. SVM vs. kNN) is easy to build.

"Fine-tuning" vs. the other methods in the project
---------------------------------------------------
* Linear probe / SVM / kNN keep the backbone FROZEN: features are computed once
  and only a cheap classifier is trained on top.
* Fine-tuning UPDATES every weight of the backbone. It usually gives the best
  accuracy, but costs far more compute and can "forget" useful pretrained
  features if the learning rate is too high. The tricks below (small backbone LR,
  layer-wise LR decay, warmup, cosine schedule) exist to prevent exactly that.

Quick start (on the RTX 5070 machine)
-------------------------------------
    # 1) 30-second pipeline check with fake data, no downloads of datasets/weights:
    python finetune_dinov2.py --smoke-test

    # 2) a real run:
    python finetune_dinov2.py --dataset imagenette --model vitb14 --epochs 10

    # 3) everything (see run_all.sh / run_all.ps1)

Run `python finetune_dinov2.py --help` for every option.

The same code is available as a step-by-step notebook: finetune_dinov2.ipynb.
"""

# ==== SECTION: imports ====
import argparse
import csv
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from tqdm.auto import tqdm

# ==== SECTION: constants ====
# DINOv2 was pretrained on images normalised with the standard ImageNet statistics,
# so we must normalise our inputs the same way, otherwise the pretrained weights
# "see" inputs with a different distribution than they were trained on.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Number of classes per dataset.
NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "imagenette": 10, "imagenet30": 30}

# CIFAR images are only 32x32 pixels. We keep them small on the CPU side (cheap
# augmentation, cheap transfer to the GPU) and upscale them to 224x224 on the GPU.
SMALL_IMAGE_DATASETS = {"cifar10", "cifar100"}

# Width of the feature vector (the "embedding dimension") of each DINOv2 size.
#   vits14 ~ 21M params, vitb14 ~ 86M, vitl14 ~ 300M, vitg14 ~ 1.1B.
# "/14" = each image patch is 14x14 pixels, so a 224x224 image -> 16x16 = 256 patches.
EMBED_DIM = {"vits14": 384, "vitb14": 768, "vitl14": 1024, "vitg14": 1536}


# ==== SECTION: utils ====
def set_seed(seed: int) -> None:
    """Make runs repeatable: same seed -> same data split, same head init, same shuffling.

    (GPU kernels are not 100% deterministic, so two runs with the same seed can still
    differ in the last decimal. That's why the project uses several seeds and reports
    mean +- std.)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Pick the best available accelerator: NVIDIA GPU (cuda) > Apple GPU (mps) > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def find_imagenet30_root(root: Path) -> Path:
    """Return the folder that contains ImageNet-30's `train/` and `test/` sub-folders.

    The VIBE repo's tarball (imagenet_subset.tar.gz) is extracted into data/, and their
    code reads data/imagenet-30/{train,test}. In case the folder ended up named
    differently, we also search one and two levels down.
    """
    root = Path(root)
    candidates = [root] + [p for p in root.glob("*") if p.is_dir()] + [p for p in root.glob("*/*") if p.is_dir()]
    for c in candidates:
        if (c / "train").is_dir() and (c / "test").is_dir():
            return c
    raise FileNotFoundError(
        f"Could not find ImageNet-30 under {root}. Expected <root>/train/<class>/*.JPEG and "
        f"<root>/test/<class>/*.JPEG. Download imagenet_subset.tar.gz from the VIBE README "
        f"(https://github.com/ivansabolic/VIBE#%EF%B8%8F-datapreparation), extract it into "
        f"data/ and pass --imagenet30-root if it lives somewhere else."
    )


# ==== SECTION: data ====
def build_transforms(dataset: str, img_size: int, train: bool) -> T.Compose:
    """CPU-side image transforms. They output uint8 tensors (0..255), NOT normalised floats.

    Why uint8? It is 4x smaller than float32, so moving batches to the GPU is faster.
    Conversion to float, resizing (for CIFAR) and normalisation happen on the GPU in
    `gpu_preprocess` below, where they are practically free.

    Augmentation (train only) = random changes to the image so the model sees a
    slightly different version every epoch; this reduces overfitting.
    """
    if dataset in SMALL_IMAGE_DATASETS:
        # CIFAR: standard augmentation at the native 32x32 resolution:
        # pad by 4 px and take a random 32x32 crop (small shifts) + random horizontal flip.
        if train:
            return T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.PILToTensor()])
        return T.Compose([T.PILToTensor()])

    # Imagenette / ImageNet-30: normal-sized photos -> standard ImageNet recipe.
    if train:
        # RandomResizedCrop: take a random part of the image (8%..100% of its area,
        # random aspect ratio) and resize it to img_size x img_size. Strong but standard.
        return T.Compose([
            T.RandomResizedCrop(img_size, interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(),
            T.PILToTensor(),
        ])
    # Test: deterministic. Resize the short side to 256/224 * img_size, then take the
    # centre crop. (For img_size=224 that is the classic "resize 256, crop 224".)
    return T.Compose([
        T.Resize(int(round(img_size * 256 / 224)), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(img_size),
        T.PILToTensor(),
    ])


def build_base_dataset(name: str, data_root: Path, train: bool, transform, imagenet30_root=None):
    """Create the torchvision dataset object for one split (train=True/False)."""
    data_root = Path(data_root)
    if name == "cifar10":
        return torchvision.datasets.CIFAR10(data_root, train=train, transform=transform, download=True)
    if name == "cifar100":
        return torchvision.datasets.CIFAR100(data_root, train=train, transform=transform, download=True)
    if name == "imagenette":
        # torchvision has Imagenette built in (fast.ai's 10 easy ImageNet classes).
        # size="320px" = images whose short side is 320 px (smaller download, plenty for 224 crops).
        # download=True only downloads if the folder isn't there yet.
        split = "train" if train else "val"
        return torchvision.datasets.Imagenette(data_root, split=split, size="320px", transform=transform, download=True)
    if name == "imagenet30":
        root = find_imagenet30_root(imagenet30_root or data_root / "imagenet-30")
        return torchvision.datasets.ImageFolder(root / ("train" if train else "test"), transform=transform)
    raise ValueError(f"Unknown dataset: {name}")


def build_datasets(name, data_root, img_size=224, val_fraction=0.0, seed=0,
                   imagenet30_root=None, smoke_test=False):
    """Return {"train", "val" (or None), "test"} datasets and the number of classes.

    Validation split
    ----------------
    The test set must only be used for the FINAL number. If you tune hyper-parameters
    (learning rate, epochs...) by looking at test accuracy, the test accuracy becomes
    optimistic ("test-set leakage"). The clean way: hold out `val_fraction` of the
    TRAINING set as a validation set, tune on that, and report test accuracy once.

    Implementation note: we build the train set twice -- once with train (random)
    transforms and once with test (deterministic) transforms -- and use
    torch.utils.data.Subset with disjoint index lists. Only library classes are used,
    which keeps DataLoader worker processes happy on Windows/Jupyter.
    """
    train_tf = build_transforms(name if not smoke_test else "cifar10", img_size, train=True)
    test_tf = build_transforms(name if not smoke_test else "cifar10", img_size, train=False)

    if smoke_test:
        # FakeData = random-noise images with random labels. Only used to check that the
        # whole pipeline (data -> GPU -> model -> loss -> optimizer -> logging) runs.
        n_cls = NUM_CLASSES[name]
        mk = lambda n, tf, off: torchvision.datasets.FakeData(n, (3, 32, 32), n_cls, transform=tf, random_offset=off)
        train_aug, train_plain, test = mk(256, train_tf, 0), mk(256, test_tf, 0), mk(128, test_tf, 10_000)
    else:
        train_aug = build_base_dataset(name, data_root, True, train_tf, imagenet30_root)
        train_plain = build_base_dataset(name, data_root, True, test_tf, imagenet30_root) if val_fraction > 0 else None
        test = build_base_dataset(name, data_root, False, test_tf, imagenet30_root)

    val = None
    if val_fraction > 0:
        g = torch.Generator().manual_seed(seed)              # same seed -> same split
        perm = torch.randperm(len(train_aug), generator=g).tolist()
        n_val = int(len(perm) * val_fraction)
        val = Subset(train_plain, perm[:n_val])               # deterministic transforms
        train_aug = Subset(train_aug, perm[n_val:])            # augmented transforms
    return {"train": train_aug, "val": val, "test": test}, NUM_CLASSES[name]


def build_loader(ds, batch_size, shuffle, num_workers, device):
    """Wrap a dataset in a DataLoader (batches + parallel image decoding in worker processes)."""
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),       # page-locked RAM -> faster copies to GPU
        drop_last=shuffle,                         # drop incomplete last batch only when training
        persistent_workers=num_workers > 0,        # don't restart workers every epoch
    )


def gpu_preprocess(x_uint8: torch.Tensor, img_size: int, device: torch.device) -> torch.Tensor:
    """uint8 batch [B,3,H,W] -> normalised float batch [B,3,img_size,img_size] on the GPU.

    * For CIFAR (32x32) this is where the upscaling to 224x224 happens. Doing it on the
      GPU is ~free; doing it on the CPU for 50k images per epoch is a classic bottleneck.
    * img_size must be a multiple of 14 (the patch size), e.g. 224 = 16 * 14.
    """
    x = x_uint8.to(device, non_blocking=True).float().div_(255.0)
    if x.shape[-1] != img_size or x.shape[-2] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode="bicubic", align_corners=False).clamp_(0, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


# ==== SECTION: model ====
def load_backbone(model: str = "vitb14", registers: bool = False, pretrained: bool = True) -> nn.Module:
    """Download (first time only) and build a DINOv2 backbone via torch.hub.

    torch.hub fetches the model code from github.com/facebookresearch/dinov2 and the
    weights from Meta's servers, and caches both (~/.cache/torch/hub), so later runs are offline.

    registers=True loads the "_reg" variant ("Vision Transformers Need Registers", 2023):
    4 extra learnable tokens that soak up attention artefacts. Optional extra experiment.
    """
    name = f"dinov2_{model}" + ("_reg" if registers else "")
    # Optional: point the env var DINOV2_REPO at a local clone of the dinov2 repo
    # (git clone https://github.com/facebookresearch/dinov2) to load the code offline.
    local_repo = os.environ.get("DINOV2_REPO")
    if local_repo:
        return torch.hub.load(local_repo, name, source="local", pretrained=pretrained)
    return torch.hub.load("facebookresearch/dinov2", name, pretrained=pretrained, trust_repo=True)


class DinoV2Classifier(nn.Module):
    """DINOv2 backbone + linear classification head.

    How the backbone turns an image into features (ViT in 4 steps):
      1. cut the 224x224 image into 16x16 = 256 patches of 14x14 px,
      2. project each patch to a vector ("patch token") and add a position embedding,
      3. prepend a learnable [CLS] token, run all tokens through N transformer blocks
         (self-attention lets every token look at every other token),
      4. output: the final [CLS] token (global image summary) + 256 patch tokens.

    head_input:
      "cls"      -> classify from the CLS token only           (dim = D)
      "cls+avg"  -> concatenate CLS with the mean of the patch tokens (dim = 2D);
                    this is what the DINOv2 paper uses for its linear evaluations.
    """

    def __init__(self, backbone: nn.Module, embed_dim: int, num_classes: int, head_input: str = "cls"):
        super().__init__()
        self.backbone = backbone
        self.head_input = head_input
        in_dim = embed_dim * (2 if head_input == "cls+avg" else 1)
        self.head = nn.Linear(in_dim, num_classes)
        # Small init for the new head: at the start its outputs are ~0 -> uniform
        # predictions -> the large initial gradients don't wreck the pretrained backbone.
        nn.init.trunc_normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone.forward_features(x)       # dict with the normalised tokens
        cls = out["x_norm_clstoken"]                  # [B, D]
        if self.head_input == "cls+avg":
            patch_mean = out["x_norm_patchtokens"].mean(dim=1)   # [B, 256, D] -> [B, D]
            return torch.cat([cls, patch_mean], dim=1)           # [B, 2D]
        return cls

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))            # logits [B, num_classes]


class CheckpointedBlock(nn.Module):
    """Gradient checkpointing for one transformer block (trades compute for memory).

    Normally, every block's intermediate activations are kept in GPU memory until the
    backward pass. With checkpointing we throw them away and recompute them during the
    backward pass: ~30% slower, but needs much less VRAM -> lets a larger model or
    batch fit on a 12 GB card.
    """

    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.block, x, use_reentrant=False)
        return self.block(x)


def enable_grad_checkpointing(backbone: nn.Module) -> None:
    for i in range(len(backbone.blocks)):
        backbone.blocks[i] = CheckpointedBlock(backbone.blocks[i])


# ==== SECTION: optim ====
def get_layer_id(param_name: str, num_blocks: int) -> int:
    """Map a parameter name to a "depth" used for layer-wise learning-rate decay.

    0               = embeddings (patch_embed, cls_token, pos_embed, register tokens)
    1..num_blocks   = transformer block i (block 0 -> 1, ...)
    num_blocks + 1  = final norm + classification head
    """
    if param_name.startswith("backbone."):
        name = param_name[len("backbone."):]
        if name.startswith(("cls_token", "pos_embed", "patch_embed", "register_tokens", "mask_token")):
            return 0
        if name.startswith("blocks."):
            parts = name.split(".")
            # "blocks.7.attn..."  (or "blocks.<chunk>.7.attn..." if the model uses block chunks)
            idx = int(parts[2]) if parts[2].isdigit() else int(parts[1])
            return idx + 1
    return num_blocks + 1


def build_param_groups(model: DinoV2Classifier, backbone_lr: float, head_lr: float,
                       weight_decay: float, layer_decay: float):
    """Build optimizer parameter groups with layer-wise LR decay (LLRD) and selective weight decay.

    LLRD: lower layers of a pretrained network learn general features (edges,
    textures) that transfer well, so we change them LESS. Block i gets
        lr = backbone_lr * layer_decay ** (num_blocks + 1 - layer_id)
    e.g. with layer_decay=0.75, 12 blocks: last block ~0.75 * backbone_lr, first block
    ~0.03 * backbone_lr. layer_decay=1.0 turns LLRD off (same LR everywhere).

    The new head is random, so it needs a much larger LR (head_lr) to learn quickly.

    Weight decay (L2-like regularisation) is NOT applied to biases, LayerNorm weights,
    and the special tokens/position embeddings -- standard practice for transformers.
    """
    num_blocks = len(model.backbone.blocks)
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        layer_id = get_layer_id(name, num_blocks)
        is_head = name.startswith("head.")
        no_wd = p.ndim == 1 or name.endswith(("cls_token", "pos_embed", "register_tokens", "mask_token"))
        if is_head:
            lr = head_lr
        else:
            lr = backbone_lr * (layer_decay ** (num_blocks + 1 - layer_id))
        key = f"{'head' if is_head else f'layer{layer_id:02d}'}_{'nowd' if no_wd else 'wd'}"
        if key not in groups:
            groups[key] = {"params": [], "lr": lr, "initial_lr": lr, "weight_decay": 0.0 if no_wd else weight_decay,
                           "name": key}
        groups[key]["params"].append(p)
    return list(groups.values())


def build_scheduler(optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup, then cosine decay to 0. Stepped once per optimizer step.

    Warmup: start with a tiny LR and ramp up, so the random head can settle before
    big updates flow back into the pretrained backbone.
    Cosine: smoothly lower the LR to 0 by the end -- usually beats a constant LR.
    """
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


# ==== SECTION: train_eval ====
def autocast_ctx(device: torch.device, enabled: bool = True):
    """Mixed precision: run the heavy matrix multiplications in bfloat16 on CUDA.

    bf16 halves memory for activations and uses the RTX 5070's tensor cores (much faster).
    Unlike float16, bf16 has the same exponent range as float32, so no GradScaler needed.
    On Mac (mps) / CPU we simply stay in float32.
    """
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def train_one_epoch(model, loader, optimizer, scheduler, device, img_size, accum_steps=1,
                    label_smoothing=0.1, grad_clip=1.0, max_steps=None, use_amp=True, epoch=0):
    """One pass over the training set. Returns (mean loss, train accuracy, images/sec)."""
    model.train()
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    # label_smoothing=0.1: the target is 0.9 for the true class and 0.1 spread over the
    # rest. Discourages over-confident predictions; a small, standard regulariser.
    total_loss, correct, seen = 0.0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()
    pbar = tqdm(loader, desc=f"train ep{epoch}", leave=False)
    for step, (x, y) in enumerate(pbar):
        if max_steps is not None and step >= max_steps:
            break
        x = gpu_preprocess(x, img_size, device)
        y = y.to(device, non_blocking=True)
        with autocast_ctx(device, use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        # Gradient accumulation: with accum_steps=k we sum gradients over k small batches
        # before one optimizer step -> behaves like a k-times larger batch, same VRAM.
        (loss / accum_steps).backward()
        if (step + 1) % accum_steps == 0:
            # Gradient clipping: cap the overall gradient norm to avoid rare huge updates.
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        seen += y.size(0)
        pbar.set_postfix(loss=f"{total_loss / seen:.3f}", acc=f"{correct / seen:.3f}",
                         lr=f"{max(g['lr'] for g in optimizer.param_groups):.2e}")
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    return total_loss / max(1, seen), correct / max(1, seen), seen / max(elapsed, 1e-9)


@torch.no_grad()
def evaluate(model, loader, device, img_size, use_amp=True, max_steps=None, desc="eval"):
    """Top-1 / top-5 accuracy and mean loss on a dataset (no gradients, no augmentation)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, top1, top5, seen = 0.0, 0, 0, 0
    for step, (x, y) in enumerate(tqdm(loader, desc=desc, leave=False)):
        if max_steps is not None and step >= max_steps:
            break
        x = gpu_preprocess(x, img_size, device)
        y = y.to(device, non_blocking=True)
        with autocast_ctx(device, use_amp):
            logits = model(x)
        total_loss += criterion(logits.float(), y).item() * y.size(0)
        k = min(5, logits.size(1))
        topk = logits.topk(k, dim=1).indices                       # [B, k]
        top1 += (topk[:, 0] == y).sum().item()
        top5 += (topk == y[:, None]).any(dim=1).sum().item()
        seen += y.size(0)
    return {"loss": total_loss / max(1, seen), "top1": top1 / max(1, seen), "top5": top5 / max(1, seen)}


# ==== SECTION: logging ====
def append_summary(row: dict, path: Path) -> None:
    """Append one result line to a CSV shared by all methods (creates the header if new)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


# ==== SECTION: run ====
DEFAULT_CONFIG = dict(
    dataset="imagenette",      # cifar10 | cifar100 | imagenette | imagenet30
    model="vitb14",            # vits14 | vitb14 | vitl14 | vitg14
    registers=False,           # use the dinov2_*_reg variant
    head_input="cls",          # "cls" or "cls+avg"
    img_size=224,              # must be a multiple of 14
    epochs=10,
    batch_size=64,             # per step; effective batch = batch_size * accum_steps
    accum_steps=1,
    backbone_lr=2e-5,          # LR of the LAST backbone block (lower blocks get less via LLRD)
    head_lr=1e-3,              # LR of the new linear head
    layer_decay=0.75,          # LLRD factor; 1.0 = off
    weight_decay=0.05,
    warmup_epochs=1.0,
    label_smoothing=0.1,
    grad_clip=1.0,
    grad_checkpointing=False,
    val_fraction=0.0,          # e.g. 0.1 to tune hyper-parameters on a validation split
    seed=0,
    num_workers=8,
    use_amp=True,              # bf16 autocast on CUDA
    compile=False,             # torch.compile (Linux + triton; can speed up ~10-30%)
    data_root="data",
    imagenet30_root=None,
    out_dir="runs",
    summary_csv="results/summary.csv",
    save_checkpoint=False,     # save final weights (~350 MB for vitb14)
    max_steps_per_epoch=None,  # limit steps (quick timing tests)
    skip_if_done=False,        # skip if summary_csv already has this (dataset, model, head, seed, epochs)
    smoke_test=False,
)


def find_finished_run(cfg: dict):
    """Return the summary.csv row of an identical finished run, or None.

    Used by the batch scripts: if a batch was interrupted (PC slept, crash, Ctrl+C),
    running the same batch again skips everything that already finished.
    """
    path = Path(cfg["summary_csv"])
    if not path.exists():
        return None
    model_tag = cfg["model"] + ("_reg" if cfg["registers"] else "")
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("method") == "finetune" and row.get("dataset") == cfg["dataset"]
                    and row.get("model") == model_tag and row.get("head_input") == cfg["head_input"]
                    and str(row.get("seed")) == str(cfg["seed"]) and str(row.get("epochs")) == str(cfg["epochs"])):
                return row
    return None


def run_experiment(cfg: dict) -> dict:
    """The whole pipeline for one (dataset, model, seed) run. Returns the final results dict."""
    cfg = {**DEFAULT_CONFIG, **cfg}
    assert cfg["img_size"] % 14 == 0, "img_size must be a multiple of the patch size 14"
    if cfg["smoke_test"]:
        cfg.update(epochs=1, max_steps_per_epoch=4, batch_size=8, num_workers=0, model=cfg["model"])
    if cfg["skip_if_done"] and not cfg["smoke_test"]:
        done = find_finished_run(cfg)
        if done is not None:
            print(f"SKIP: {cfg['dataset']} {cfg['model']} seed {cfg['seed']} already done "
                  f"(test top-1 {done['test_top1']}, {done['run_dir']})")
            return done
    set_seed(cfg["seed"])
    device = get_device()

    # Speed knobs for NVIDIA GPUs: TF32 matmuls for any remaining float32 math, and let
    # cuDNN pick the fastest kernels for our fixed input size.
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()

    run_name = (f"finetune_{cfg['dataset']}_{cfg['model']}{'_reg' if cfg['registers'] else ''}"
                f"_seed{cfg['seed']}_{datetime.now():%Y%m%d-%H%M%S}")
    if cfg["smoke_test"]:
        run_name = "smoke_" + run_name
    run_dir = Path(cfg["out_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else device.type})")
    print(f"Run dir: {run_dir}")

    # ---- data ----
    ds, num_classes = build_datasets(cfg["dataset"], cfg["data_root"], cfg["img_size"], cfg["val_fraction"],
                                     cfg["seed"], cfg["imagenet30_root"], cfg["smoke_test"])
    nw = cfg["num_workers"]
    train_loader = build_loader(ds["train"], cfg["batch_size"], True, nw, device)
    test_loader = build_loader(ds["test"], cfg["batch_size"] * 2, False, nw, device)
    val_loader = build_loader(ds["val"], cfg["batch_size"] * 2, False, nw, device) if ds["val"] is not None else None
    print(f"train={len(ds['train'])}  val={len(ds['val']) if ds['val'] is not None else 0}  "
          f"test={len(ds['test'])}  classes={num_classes}")

    # ---- model ----
    backbone = load_backbone(cfg["model"], cfg["registers"], pretrained=not cfg["smoke_test"])
    if cfg["grad_checkpointing"]:
        enable_grad_checkpointing(backbone)
    model = DinoV2Classifier(backbone, EMBED_DIM[cfg["model"]], num_classes, cfg["head_input"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params / 1e6:.1f}M (all trainable)")

    # ---- optimizer + schedule ----
    param_groups = build_param_groups(model, cfg["backbone_lr"], cfg["head_lr"], cfg["weight_decay"],
                                      cfg["layer_decay"])
    # AdamW = Adam with "decoupled" weight decay; the standard optimizer for ViTs.
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999))
    steps_per_epoch = len(train_loader)
    if cfg["max_steps_per_epoch"]:
        steps_per_epoch = min(steps_per_epoch, cfg["max_steps_per_epoch"])
    opt_steps_per_epoch = max(1, steps_per_epoch // cfg["accum_steps"])
    total_steps = opt_steps_per_epoch * cfg["epochs"]
    scheduler = build_scheduler(optimizer, int(cfg["warmup_epochs"] * opt_steps_per_epoch), total_steps)

    fwd_model = torch.compile(model) if cfg["compile"] else model

    # ---- training loop ----
    history = []
    best_val, test_at_best_val = -1.0, None
    t_start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss, tr_acc, ips = train_one_epoch(
            fwd_model, train_loader, optimizer, scheduler, device, cfg["img_size"], cfg["accum_steps"],
            cfg["label_smoothing"], cfg["grad_clip"], cfg["max_steps_per_epoch"], cfg["use_amp"], epoch)
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "imgs_per_sec": ips,
               "elapsed_min": (time.time() - t_start) / 60}
        if val_loader is not None:
            v = evaluate(fwd_model, val_loader, device, cfg["img_size"], cfg["use_amp"], cfg["max_steps_per_epoch"], "val")
            row.update(val_loss=v["loss"], val_top1=v["top1"], val_top5=v["top5"])
        # Test accuracy every epoch is logged for the learning-curve plots ONLY.
        # The number we REPORT is the final epoch's (or the one at the best *val* epoch),
        # never "the best test epoch" -- picking that would be test-set leakage.
        te = evaluate(fwd_model, test_loader, device, cfg["img_size"], cfg["use_amp"], cfg["max_steps_per_epoch"], "test")
        row.update(test_loss=te["loss"], test_top1=te["top1"], test_top5=te["top5"])
        if val_loader is not None and row["val_top1"] > best_val:
            best_val, test_at_best_val = row["val_top1"], te["top1"]
        history.append(row)
        msg = f"[ep {epoch}/{cfg['epochs']}] loss {tr_loss:.3f} train {tr_acc:.4f} | test top1 {te['top1']:.4f}"
        if val_loader is not None:
            msg += f" | val top1 {row['val_top1']:.4f}"
        print(msg + f" | {ips:.0f} img/s | {row['elapsed_min']:.1f} min")
        # rewrite the history file every epoch so a crash doesn't lose everything
        with open(run_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[-1].keys()))
            w.writeheader()
            w.writerows(history)

    train_time = time.time() - t_start
    peak_vram = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else float("nan")
    final = history[-1]
    results = {
        "method": "finetune",
        "dataset": cfg["dataset"],
        "model": cfg["model"] + ("_reg" if cfg["registers"] else ""),
        "head_input": cfg["head_input"],
        "seed": cfg["seed"],
        "epochs": cfg["epochs"],
        "test_top1": round(final["test_top1"], 5),
        "test_top5": round(final["test_top5"], 5),
        "test_top1_at_best_val": round(test_at_best_val, 5) if test_at_best_val is not None else "",
        "train_time_min": round(train_time / 60, 2),
        "imgs_per_sec": round(float(np.mean([h["imgs_per_sec"] for h in history])), 1),
        "peak_vram_gb": round(peak_vram, 2),
        "batch_size": cfg["batch_size"] * cfg["accum_steps"],
        "backbone_lr": cfg["backbone_lr"],
        "head_lr": cfg["head_lr"],
        "layer_decay": cfg["layer_decay"],
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else device.type,
        "run_dir": str(run_dir),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    if not cfg["smoke_test"]:
        append_summary(results, cfg["summary_csv"])
    if cfg["save_checkpoint"]:
        torch.save(model.state_dict(), run_dir / "model.pt")
    print("\nFINAL:", json.dumps({k: results[k] for k in ("dataset", "model", "seed", "test_top1", "test_top5",
                                                          "train_time_min", "peak_vram_gb")}))
    return results


# ==== SECTION: cli ====
def parse_args() -> dict:
    p = argparse.ArgumentParser(description="Full fine-tuning of DINOv2 for image classification.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    d = DEFAULT_CONFIG
    p.add_argument("--dataset", default=d["dataset"], choices=list(NUM_CLASSES))
    p.add_argument("--model", default=d["model"], choices=list(EMBED_DIM))
    p.add_argument("--registers", action="store_true", help="use the dinov2_*_reg variant")
    p.add_argument("--head-input", default=d["head_input"], choices=["cls", "cls+avg"])
    p.add_argument("--img-size", type=int, default=d["img_size"])
    p.add_argument("--epochs", type=int, default=d["epochs"])
    p.add_argument("--batch-size", type=int, default=d["batch_size"])
    p.add_argument("--accum-steps", type=int, default=d["accum_steps"], help="gradient accumulation steps")
    p.add_argument("--backbone-lr", type=float, default=d["backbone_lr"])
    p.add_argument("--head-lr", type=float, default=d["head_lr"])
    p.add_argument("--layer-decay", type=float, default=d["layer_decay"])
    p.add_argument("--weight-decay", type=float, default=d["weight_decay"])
    p.add_argument("--warmup-epochs", type=float, default=d["warmup_epochs"])
    p.add_argument("--label-smoothing", type=float, default=d["label_smoothing"])
    p.add_argument("--grad-clip", type=float, default=d["grad_clip"])
    p.add_argument("--grad-checkpointing", action="store_true", help="save VRAM, ~30%% slower")
    p.add_argument("--val-fraction", type=float, default=d["val_fraction"])
    p.add_argument("--seed", type=int, default=d["seed"])
    p.add_argument("--num-workers", type=int, default=d["num_workers"])
    p.add_argument("--no-amp", action="store_true", help="disable bf16 mixed precision")
    p.add_argument("--compile", action="store_true", help="torch.compile the model")
    p.add_argument("--data-root", default=d["data_root"])
    p.add_argument("--imagenet30-root", default=d["imagenet30_root"])
    p.add_argument("--out-dir", default=d["out_dir"])
    p.add_argument("--summary-csv", default=d["summary_csv"])
    p.add_argument("--save-checkpoint", action="store_true")
    p.add_argument("--max-steps-per-epoch", type=int, default=d["max_steps_per_epoch"])
    p.add_argument("--skip-if-done", action="store_true",
                   help="skip this run if results/summary.csv already contains it (used by the batch scripts)")
    p.add_argument("--smoke-test", action="store_true",
                   help="fake data + random weights, 4 steps: checks the pipeline in ~1 min")
    a = vars(p.parse_args())
    a["use_amp"] = not a.pop("no_amp")
    return a


# The `if __name__ == "__main__"` guard is REQUIRED on Windows (and macOS): DataLoader
# workers start new Python processes that re-import this file; without the guard each
# worker would start training again.
if __name__ == "__main__":
    run_experiment(parse_args())
