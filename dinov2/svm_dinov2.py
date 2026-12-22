"""
svm_dinov2.py -- SVM classification on FROZEN DINOv2 features.

What this script does
---------------------
1. Runs every image of the train and test sets once through the pretrained DINOv2
   backbone WITHOUT training it ("frozen"), and saves the feature vectors to
   features/<dataset>_<model>_<split>.npz (so this expensive step only happens once).
2. Trains a linear Support Vector Machine (SVM) on those vectors. The regularisation
   strength C is chosen on a validation split carved out of the TRAINING features,
   then the SVM is refit on all training features and evaluated once on the test set.
3. Optionally also trains an RBF-kernel SVM on a subset (it scales badly with N).
4. Appends the result to results/summary.csv (same file as the fine-tuning runs).

Why an SVM on frozen features?
------------------------------
If the pretrained features are good, classes are already (almost) linearly separable
in feature space, so a simple linear classifier is enough. Comparing it with full
fine-tuning tells you how much the backbone itself has to change for the task.
SVM vs. linear probe: both are LINEAR classifiers on the same features. The probe
(logistic regression / a linear layer trained with cross-entropy) and the SVM
(hinge loss, maximises the margin) differ only in the loss, so expect similar accuracy.

On an NVIDIA GPU (RTX 5070) both the feature extraction and the linear SVM run on the GPU.
On a Mac the extraction uses the Apple GPU (mps) and the SVM runs on the CPU (slow for CIFAR-100).

    python svm_dinov2.py --smoke-test                       # pipeline check, ~1 min
    python svm_dinov2.py --dataset cifar10 --model vitb14   # real run
    python svm_dinov2.py --dataset cifar100 --rbf           # + RBF SVM on a 10k subset

Feature cache format (share it with your partner for the linear probe / kNN):
    np.load("features/cifar10_vitb14_train.npz") -> keys
        "cls"        float32 [N, D]   final CLS token (after the last LayerNorm)
        "patch_mean" float32 [N, D]   mean of the 256 patch tokens
        "labels"     int64   [N]
"""

# ==== SECTION: svm_imports ====
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC, LinearSVC
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

# ==== SECTION: svm_shared_imports ====
# Reuse the data pipeline and model loader from the fine-tuning script (same folder),
# so both methods see EXACTLY the same images and preprocessing.
from finetune_dinov2 import (EMBED_DIM, NUM_CLASSES, append_summary, autocast_ctx, build_base_dataset,
                             build_transforms, get_device, gpu_preprocess, load_backbone, set_seed)
import torchvision


# ==== SECTION: features ====
def feature_cache_path(cache_dir, dataset: str, model: str, split: str) -> Path:
    return Path(cache_dir) / f"{dataset}_{model}_{split}.npz"


@torch.no_grad()
def extract_features(backbone, loader, device, img_size: int, use_amp: bool = True):
    """Run the frozen backbone over a whole dataset. Returns (cls, patch_mean, labels) numpy arrays.

    model.eval() + torch.no_grad(): no dropout, no gradient bookkeeping -> fast and
    memory-light. That's why frozen-feature methods are so much cheaper than fine-tuning:
    one forward pass per image, ever.
    """
    backbone.eval()
    cls_all, patch_all, y_all = [], [], []
    for x, y in tqdm(loader, desc="extract", leave=False):
        x = gpu_preprocess(x, img_size, device)
        with autocast_ctx(device, use_amp):
            out = backbone.forward_features(x)
        cls_all.append(out["x_norm_clstoken"].float().cpu())
        patch_all.append(out["x_norm_patchtokens"].float().mean(dim=1).cpu())
        y_all.append(y)
    return (torch.cat(cls_all).numpy(), torch.cat(patch_all).numpy(), torch.cat(y_all).numpy().astype(np.int64))


def get_features(cfg: dict, split: str, backbone=None):
    """Load cached features for one split ("train"/"test"), or compute and cache them.

    No augmentation here: frozen features are computed once per image with the
    deterministic TEST transforms (CIFAR: upscale 32->224; others: resize + centre crop).
    """
    model_tag = cfg["model"] + ("_reg" if cfg["registers"] else "")
    path = feature_cache_path(cfg["cache_dir"], cfg["dataset"] if not cfg["smoke_test"] else "smoke",
                              model_tag, split)
    if path.exists() and not cfg["smoke_test"]:
        d = np.load(path)
        print(f"loaded cached features {path}  {d['cls'].shape}")
        return {k: d[k] for k in ("cls", "patch_mean", "labels")}, backbone

    device = get_device()
    if backbone is None:
        backbone = load_backbone(cfg["model"], cfg["registers"], pretrained=not cfg["smoke_test"]).to(device)
    tf = build_transforms(cfg["dataset"] if not cfg["smoke_test"] else "cifar10", cfg["img_size"], train=False)
    if cfg["smoke_test"]:
        n = 200 if split == "train" else 100
        ds = torchvision.datasets.FakeData(n, (3, 32, 32), NUM_CLASSES[cfg["dataset"]], transform=tf,
                                           random_offset=0 if split == "train" else 10_000)
    else:
        ds = build_base_dataset(cfg["dataset"], cfg["data_root"], split == "train", tf, cfg["imagenet30_root"])
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"],
                        pin_memory=device.type == "cuda", persistent_workers=False)
    t0 = time.time()
    cls, patch_mean, labels = extract_features(backbone, loader, device, cfg["img_size"], cfg["use_amp"])
    print(f"extracted {split}: {cls.shape} in {time.time() - t0:.0f}s on {device}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, cls=cls, patch_mean=patch_mean, labels=labels)
    return {"cls": cls, "patch_mean": patch_mean, "labels": labels}, backbone


# ==== SECTION: svm ====
def make_X(feats: dict, head_input: str) -> np.ndarray:
    """Pick the feature vector (CLS, or CLS concatenated with mean patch) and L2-normalise it.

    L2 normalisation (every vector gets length 1) is standard for SSL features: it
    removes differences in feature *magnitude* and keeps only the *direction*.
    """
    X = feats["cls"] if head_input == "cls" else np.concatenate([feats["cls"], feats["patch_mean"]], axis=1)
    return normalize(X, norm="l2")


class NewtonLinearSVM:
    """The same linear SVM as sklearn's LinearSVC, solved on the GPU.

    sklearn's LinearSVC runs on one CPU core and trains the one-vs-rest classifiers one after
    another, which is very slow for CIFAR-100 (100 classifiers, 50k images). This class minimises
    exactly the same objective, for every class c (targets t = +1 for class c, -1 for the rest):

        0.5 * ||w||^2  +  C * sum_i max(0, 1 - t_i * (w . x_i))^2        (squared hinge loss)

    (x has a constant 1 appended, so the last weight is the bias -- as in LinearSVC.)

    The problem is convex, so it has ONE optimum and any correct solver finds the same classifier.
    We use Newton's method: only the points inside the margin (t * f < 1, the "support vectors")
    contribute, giving
        gradient  g = w - 2C * X_sv^T (t - f)_sv
        Hessian   H = I + 2C * X_sv^T X_sv
        step      w <- w - s * H^-1 g        (s = step size from a backtracking line search)
    which usually converges in 10-50 steps. Everything uses float64: DINOv2 feature dimensions are
    strongly correlated, so H is ill-conditioned, and float32 rounding can make it lose positive
    definiteness (then the Cholesky factorisation fails). To save time, the first step's matrix
    (at w = 0 every point is a support vector) is computed once and shared by all classes.
    """

    def __init__(self, C=1.0, max_iter=200, tol=1e-6, device=None):
        self.C, self.max_iter, self.tol = C, max_iter, tol
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _add_bias(X):
        return torch.cat([X, torch.ones(len(X), 1, dtype=X.dtype, device=X.device)], dim=1)

    @staticmethod
    def _cholesky(H):
        """Cholesky factor of H. If rounding still made H indefinite, add a little to its diagonal and
        retry: that only shortens the Newton step a bit, the optimum stays the same."""
        L, info = torch.linalg.cholesky_ex(H)
        jitter = 1e-12 * H.diagonal().max()
        while info.item() != 0:
            L, info = torch.linalg.cholesky_ex(H + jitter * torch.eye(len(H), dtype=H.dtype, device=H.device))
            jitter = jitter * 100
        return L

    @torch.no_grad()
    def fit(self, X, y):
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        X64 = self._add_bias(torch.as_tensor(X, dtype=torch.float64, device=self.device))
        yt = torch.as_tensor(y_idx, device=self.device)
        d, k, C = X64.shape[1], len(self.classes_), self.C
        W = torch.zeros(d, k, dtype=torch.float64, device=self.device)
        eye = torch.eye(d, dtype=torch.float64, device=self.device)
        chol_first = self._cholesky(eye + 2 * C * (X64.T @ X64))   # step 1, same for every class
        self.n_iter_, self.converged_ = 0, True

        for c in range(k):                                   # one binary SVM per class
            t = torch.where(yt == c, 1.0, -1.0).double()
            w = W[:, c].clone()
            f = X64 @ w                                      # current scores
            loss = lambda w_, f_: 0.5 * w_ @ w_ + C * (1 - t * f_).clamp(min=0).square().sum()
            obj, g0 = loss(w, f), None
            done = False
            for it in range(self.max_iter):
                sv = (t * f) < 1                             # points inside the margin
                g = w - 2 * C * (X64.T @ ((t - f) * sv))
                gnorm = g.norm()
                g0 = gnorm if g0 is None else g0
                if gnorm <= self.tol * g0:
                    done = True
                    break
                if it == 0:
                    chol = chol_first
                else:
                    Xs = X64[sv]
                    chol = self._cholesky(eye + 2 * C * (Xs.T @ Xs))
                step = torch.cholesky_solve(g[:, None], chol)[:, 0]
                fs, slope, s = X64 @ step, g @ step, 1.0
                while True:                                  # backtracking line search
                    w_new, f_new = w - s * step, f - s * fs
                    obj_new = loss(w_new, f_new)
                    if obj_new <= obj - 1e-4 * s * slope or s < 1e-8:
                        break
                    s *= 0.5
                if obj_new >= obj:                           # no further progress possible numerically
                    done = bool(gnorm <= 1e-3 * g0)
                    break
                w, f, obj = w_new, f_new, obj_new
            self.n_iter_ = max(self.n_iter_, it + 1)
            self.converged_ &= done
            W[:, c] = w
        if not self.converged_:
            print("  warning: the GPU SVM solver did not fully converge")
        self.W_ = W
        return self

    @torch.no_grad()
    def predict(self, X):
        Xt = self._add_bias(torch.as_tensor(X, dtype=torch.float64, device=self.device))
        return self.classes_[(Xt @ self.W_).argmax(1).cpu().numpy()]


def fit_linear_svm(X, y, C: float, seed: int = 0, max_iter: int = 5000, solver: str = "auto"):
    """Standardise features (zero mean, unit variance per dimension) and fit a linear SVM.

    One-vs-rest: one binary SVM per class ("this class vs. all others"); prediction =
    the class with the highest score.
    C = how strongly to punish training mistakes: small C -> wider margin, more
    regularisation; large C -> fits the training data harder (risk of overfitting).
    solver: "gpu" = NewtonLinearSVM, "sklearn" = LinearSVC, "auto" = gpu if CUDA is available.
    Both minimise the same objective, so the accuracy is the same up to rounding.
    """
    scaler = StandardScaler().fit(X)
    if solver == "gpu" or (solver == "auto" and torch.cuda.is_available()):
        clf = NewtonLinearSVM(C=C)
    else:
        clf = LinearSVC(C=C, dual="auto", max_iter=max_iter, random_state=seed)
    clf.fit(scaler.transform(X), y)
    return scaler, clf


def tune_C(X, y, C_grid, val_fraction: float, seed: int, solver: str = "auto"):
    """Choose C on a stratified validation split of the TRAIN features (never the test set)."""
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=val_fraction, stratify=y, random_state=seed)
    scores = {}
    for C in C_grid:
        t0 = time.time()
        scaler, clf = fit_linear_svm(X_tr, y_tr, C, seed, solver=solver)
        scores[C] = float((clf.predict(scaler.transform(X_val)) == y_val).mean())
        print(f"  C={C:<8g} val acc {scores[C]:.4f}  ({time.time() - t0:.0f}s)")
    best_C = max(scores, key=scores.get)
    return best_C, scores


def fit_rbf_svm(X, y, subset: int, C: float, seed: int):
    """Non-linear SVM with an RBF (Gaussian) kernel on a random subset.

    The kernel SVM compares every pair of training points, so cost grows roughly with
    N^2..N^3: 10k samples takes minutes, 50k could take hours. Hence the subset.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(subset, len(X)), replace=False)
    scaler = StandardScaler().fit(X[idx])
    clf = SVC(C=C, kernel="rbf", gamma="scale")
    clf.fit(scaler.transform(X[idx]), y[idx])
    return scaler, clf


# ==== SECTION: svm_run ====
SVM_DEFAULT_CONFIG = dict(
    dataset="cifar10",
    model="vitb14",
    registers=False,
    head_input="cls",           # "cls" or "cls+avg"
    img_size=224,
    batch_size=128,             # for feature extraction only
    num_workers=4,
    use_amp=True,               # bf16 on CUDA; ignored on mps/cpu
    C_grid=(1e-4, 1e-3, 1e-2, 0.1, 1.0),
    solver="auto",              # linear SVM: "auto" (GPU if CUDA), "gpu" or "sklearn" (CPU)
    val_fraction=0.1,
    rbf=False,                  # also run the RBF SVM (same as methods=("linear", "rbf"))
    methods=("linear",),        # "linear" and/or "rbf"
    skip_if_done=False,         # skip methods already in summary_svm.csv (used by the batch script)
    rbf_subset=10_000,
    rbf_C=10.0,
    seed=0,
    data_root="data",
    imagenet30_root=None,
    cache_dir="features",
    summary_csv="results/summary.csv",
    out_dir="runs",
    smoke_test=False,
)


def svm_already_done(cfg: dict, method: str) -> bool:
    """True if summary_svm.csv already has this (method, dataset, model, head_input, seed)."""
    path = Path(cfg["summary_csv"]).with_name("summary_svm.csv")
    if not path.exists():
        return False
    import csv
    model_tag = cfg["model"] + ("_reg" if cfg["registers"] else "")
    with open(path, newline="") as f:
        return any(r.get("method") == method and r.get("dataset") == cfg["dataset"] and r.get("model") == model_tag
                   and r.get("head_input") == cfg["head_input"] and str(r.get("seed")) == str(cfg["seed"])
                   # a linear SVM tuned over a different C grid does not count as done
                   and (method != "svm_linear"
                        or {float(c) for c in json.loads(r["val_scores"])} == {float(c) for c in cfg["C_grid"]})
                   for r in csv.DictReader(f))


def run_svm(cfg: dict) -> list:
    cfg = {**SVM_DEFAULT_CONFIG, **cfg}
    if cfg["smoke_test"]:
        cfg.update(batch_size=16, num_workers=0, C_grid=(0.1, 1.0))
    methods = set(cfg["methods"]) | ({"rbf"} if cfg["rbf"] else set())
    if cfg["skip_if_done"] and not cfg["smoke_test"]:
        done = {m for m in methods if svm_already_done(cfg, "svm_" + m)}
        for m in sorted(done):
            print(f"SKIP: svm_{m} {cfg['dataset']} {cfg['model']} {cfg['head_input']} seed {cfg['seed']} already done")
        methods -= done
        if not methods:
            return []
    set_seed(cfg["seed"])
    print(f"Device for feature extraction: {get_device()}")

    # 1) features (cached after the first run)
    tr, backbone = get_features(cfg, "train")
    te, _ = get_features(cfg, "test", backbone)
    X_tr, y_tr = make_X(tr, cfg["head_input"]), tr["labels"]
    X_te, y_te = make_X(te, cfg["head_input"]), te["labels"]
    print(f"X_train {X_tr.shape}  X_test {X_te.shape}")

    model_tag = cfg["model"] + ("_reg" if cfg["registers"] else "")
    results = []

    # 2) linear SVM: tune C on validation, refit on all train, test once
    if "linear" in methods:
        print("Linear SVM, tuning C on a validation split:")
        best_C, val_scores = tune_C(X_tr, y_tr, cfg["C_grid"], cfg["val_fraction"], cfg["seed"], cfg["solver"])
        t0 = time.time()
        scaler, clf = fit_linear_svm(X_tr, y_tr, best_C, cfg["seed"], solver=cfg["solver"])
        fit_time = time.time() - t0
        acc = float((clf.predict(scaler.transform(X_te)) == y_te).mean())
        print(f"Linear SVM  best C={best_C}  ->  TEST top-1 {acc:.4f}  (fit {fit_time:.0f}s)")
        results.append({"method": "svm_linear", "dataset": cfg["dataset"], "model": model_tag,
                        "head_input": cfg["head_input"], "seed": cfg["seed"], "test_top1": round(acc, 5),
                        "C": best_C, "val_scores": json.dumps(val_scores), "train_n": len(X_tr),
                        "fit_time_min": round(fit_time / 60, 2), "timestamp": datetime.now().isoformat(timespec="seconds")})

    # 3) optional RBF SVM on a subset
    if "rbf" in methods:
        t0 = time.time()
        scaler, clf = fit_rbf_svm(X_tr, y_tr, cfg["rbf_subset"], cfg["rbf_C"], cfg["seed"])
        fit_time = time.time() - t0
        acc = float((clf.predict(scaler.transform(X_te)) == y_te).mean())
        print(f"RBF SVM (subset {cfg['rbf_subset']}, C={cfg['rbf_C']})  ->  TEST top-1 {acc:.4f}  (fit {fit_time:.0f}s)")
        results.append({"method": "svm_rbf", "dataset": cfg["dataset"], "model": model_tag,
                        "head_input": cfg["head_input"], "seed": cfg["seed"], "test_top1": round(acc, 5),
                        "C": cfg["rbf_C"], "val_scores": "", "train_n": min(cfg["rbf_subset"], len(X_tr)),
                        "fit_time_min": round(fit_time / 60, 2),
                        "timestamp": datetime.now().isoformat(timespec="seconds")})

    if not cfg["smoke_test"]:
        out = Path(cfg["out_dir"]) / f"svm_{cfg['dataset']}_{model_tag}_seed{cfg['seed']}_{datetime.now():%Y%m%d-%H%M%S}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"config": cfg, "results": results}, indent=2, default=str))
        # The shared summary file has fine-tuning columns; we write SVM results to their own file
        # with the same key columns (method, dataset, model, seed, test_top1) so they merge easily.
        svm_csv = Path(cfg["summary_csv"]).with_name("summary_svm.csv")
        for r in results:
            append_summary(r, svm_csv)
    return results


# ==== SECTION: svm_cli ====
def parse_args() -> dict:
    p = argparse.ArgumentParser(description="Linear / RBF SVM on frozen DINOv2 features.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    d = SVM_DEFAULT_CONFIG
    p.add_argument("--dataset", default=d["dataset"], choices=list(NUM_CLASSES))
    p.add_argument("--model", default=d["model"], choices=list(EMBED_DIM))
    p.add_argument("--registers", action="store_true")
    p.add_argument("--head-input", default=d["head_input"], choices=["cls", "cls+avg"])
    p.add_argument("--img-size", type=int, default=d["img_size"])
    p.add_argument("--batch-size", type=int, default=d["batch_size"])
    p.add_argument("--num-workers", type=int, default=d["num_workers"])
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--C-grid", type=float, nargs="+", default=list(d["C_grid"]))
    p.add_argument("--val-fraction", type=float, default=d["val_fraction"])
    p.add_argument("--rbf", action="store_true", help="also train an RBF-kernel SVM on a subset")
    p.add_argument("--solver", default=d["solver"], choices=["auto", "gpu", "sklearn"], help="linear SVM solver")
    p.add_argument("--methods", nargs="+", default=list(d["methods"]), choices=["linear", "rbf"])
    p.add_argument("--skip-if-done", action="store_true", help="skip methods already in results/summary_svm.csv")
    p.add_argument("--rbf-subset", type=int, default=d["rbf_subset"])
    p.add_argument("--rbf-C", type=float, default=d["rbf_C"])
    p.add_argument("--seed", type=int, default=d["seed"])
    p.add_argument("--data-root", default=d["data_root"])
    p.add_argument("--imagenet30-root", default=d["imagenet30_root"])
    p.add_argument("--cache-dir", default=d["cache_dir"])
    p.add_argument("--summary-csv", default=d["summary_csv"])
    p.add_argument("--smoke-test", action="store_true")
    a = vars(p.parse_args())
    a["use_amp"] = not a.pop("no_amp")
    a["C_grid"] = tuple(a["C_grid"])
    a["methods"] = tuple(a["methods"])
    return a


if __name__ == "__main__":
    run_svm(parse_args())
