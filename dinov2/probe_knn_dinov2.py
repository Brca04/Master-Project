"""
probe_knn_dinov2.py -- LINEAR PROBE and k-NEAREST-NEIGHBOURS on FROZEN DINOv2 features.

This is the partner's half of the DINOv2 part of the project (the other half --
full fine-tuning and the SVM -- lives in finetune_dinov2.py and svm_dinov2.py).

What this script does
---------------------
1. Feature extraction (the only GPU-heavy step, done ONCE per dataset):
   every train and test image goes through the pretrained, frozen DINOv2 backbone
   and its feature vectors are cached in features/<dataset>_<model>_<split>.npz.
   (Same code and same cache format as svm_dinov2.py, so all frozen-feature methods
   see exactly the same features.)
2. Linear probe: a single linear layer (logistic regression) trained with
   cross-entropy on the cached features. Learning rate and weight decay are chosen
   on a validation split of the TRAINING features; the probe is then retrained on
   all training features and evaluated once on the test set.
3. kNN: no training at all. A test image is classified by looking up the k most
   similar training images (cosine similarity of the features) and letting them
   vote. k is chosen on the validation split, the test set is used once.
4. Results -> results/summary_probe_knn.csv (separate from the fine-tuning file, so
   two people pushing to the same GitHub repo never get merge conflicts).

Why these two methods?
----------------------
Both measure how good the frozen features are *as they are*:
* linear probe: "are the classes linearly separable in feature space?"
* kNN: "are images of the same class close to each other in feature space?"
  kNN has no trainable parameters at all, so it is the purest test of the features.
  The DINO / DINOv2 papers report both.

Quick start
-----------
    python probe_knn_dinov2.py --smoke-test                    # ~1 min pipeline check
    python probe_knn_dinov2.py --dataset imagenette            # one dataset
    python probe_knn_dinov2.py --dataset cifar100 --head-input cls+avg

or use start_partner_windows.bat / start_partner_mac.sh (menu), or the notebook
probe_knn_dinov2.ipynb (same code, step by step).
"""

# ==== SECTION: pk_imports ====
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

# ==== SECTION: pk_shared_imports ====
# Same data pipeline, model loader and feature cache as the other two scripts.
from finetune_dinov2 import EMBED_DIM, NUM_CLASSES, append_summary, get_device, set_seed
from svm_dinov2 import get_features


# ==== SECTION: pk_common ====
def make_features(feats: dict, head_input: str) -> np.ndarray:
    """CLS token, or CLS concatenated with the mean patch token, L2-normalised to length 1.

    After L2 normalisation the dot product of two vectors IS their cosine similarity,
    which is exactly what kNN needs. The linear probe also trains more stably on
    normalised inputs.
    """
    X = feats["cls"] if head_input == "cls" else np.concatenate([feats["cls"], feats["patch_mean"]], axis=1)
    X = X.astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-12)


def split_train_val(X, y, val_fraction: float, seed: int):
    """Stratified split of the TRAIN features: every class keeps the same proportion in both parts."""
    return train_test_split(X, y, test_size=val_fraction, stratify=y, random_state=seed)


# ==== SECTION: pk_linear ====
def train_linear_probe(X, y, num_classes, lr, weight_decay, epochs=100, batch_size=1024, device=None, seed=0):
    """Train nn.Linear(D, num_classes) with cross-entropy on fixed features.

    This is multinomial logistic regression trained with mini-batch AdamW and a cosine
    LR schedule. Features are standardised (zero mean, unit variance per dimension)
    with statistics from the training data only; the same mean/std are applied to
    any data we evaluate later (stored on the returned model).

    No data augmentation: the features are computed once, which is what makes
    the probe so cheap (seconds instead of the ~35 min a fine-tuning run takes).
    """
    device = device or get_device()
    g = torch.Generator(device="cpu").manual_seed(seed)
    Xt = torch.from_numpy(X).to(device)
    yt = torch.from_numpy(y.astype(np.int64)).to(device)
    mean, std = Xt.mean(0, keepdim=True), Xt.std(0, keepdim=True).clamp(min=1e-6)
    Xt = (Xt - mean) / std

    torch.manual_seed(seed)
    model = nn.Linear(X.shape[1], num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, int(np.ceil(len(Xt) / batch_size)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g).to(device)       # reshuffle every epoch
        for i in range(0, len(Xt), batch_size):
            idx = perm[i:i + batch_size]
            loss = F.cross_entropy(model(Xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    model.feat_mean, model.feat_std = mean, std      # remember the standardisation
    return model


@torch.no_grad()
def linear_probe_accuracy(model, X, y, device=None):
    """Top-1 and top-5 accuracy of a trained probe."""
    device = device or get_device()
    Xt = (torch.from_numpy(X).to(device) - model.feat_mean) / model.feat_std
    yt = torch.from_numpy(y.astype(np.int64)).to(device)
    logits = model(Xt)
    k = min(5, logits.size(1))
    topk = logits.topk(k, dim=1).indices
    return {"top1": (topk[:, 0] == yt).float().mean().item(),
            "top5": (topk == yt[:, None]).any(1).float().mean().item()}


def tune_linear_probe(X_tr, y_tr, X_val, y_val, num_classes, lr_grid, wd_grid, epochs, device, seed):
    """Grid search over (learning rate, weight decay) on the validation split."""
    scores = {}
    for lr in lr_grid:
        for wd in wd_grid:
            t0 = time.time()
            m = train_linear_probe(X_tr, y_tr, num_classes, lr, wd, epochs, device=device, seed=seed)
            acc = linear_probe_accuracy(m, X_val, y_val, device)["top1"]
            scores[(lr, wd)] = acc
            print(f"  lr={lr:<7g} wd={wd:<7g} val top-1 {acc:.4f}  ({time.time() - t0:.0f}s)")
    best = max(scores, key=scores.get)
    return best, scores


# ==== SECTION: pk_knn ====
@torch.no_grad()
def knn_predict(train_X, train_y, query_X, num_classes, k_list, temperature=0.07, weighted=True,
                chunk=512, device=None):
    """Predict labels of query_X by voting among the k most similar training samples.

    For every query vector q (all vectors L2-normalised):
      1. similarity to every training vector: s = q . x  (= cosine similarity)
      2. take the k largest similarities and the labels of those neighbours
      3. vote:  weighted=True  -> each neighbour votes with weight exp(s / T)
                                  (the DINO paper's weighted kNN, T = 0.07):
                                  closer neighbours count much more
                weighted=False -> plain majority vote (every neighbour counts 1)
      4. predicted class = the class with the highest total vote
    Done for several k at once (they share steps 1-2), in chunks of `chunk` queries
    so the [chunk x N_train] similarity matrix fits in memory.
    Returns {k: predicted labels (numpy)}.
    """
    device = device or get_device()
    Xtr = torch.from_numpy(train_X).to(device)
    ytr = torch.from_numpy(train_y.astype(np.int64)).to(device)
    Xq = torch.from_numpy(query_X).to(device)
    kmax = max(k_list)
    preds = {k: [] for k in k_list}
    for i in range(0, len(Xq), chunk):
        sims = Xq[i:i + chunk] @ Xtr.T                         # [b, N_train] cosine similarities
        top_s, top_i = sims.topk(kmax, dim=1)                  # sorted, most similar first
        top_y = ytr[top_i]                                     # [b, kmax] neighbour labels
        w_all = (top_s / temperature).exp() if weighted else torch.ones_like(top_s)
        for k in k_list:
            votes = torch.zeros(len(top_y), num_classes, device=device)
            votes.scatter_add_(1, top_y[:, :k], w_all[:, :k])  # add each neighbour's vote to its class
            preds[k].append(votes.argmax(1).cpu())
    return {k: torch.cat(v).numpy() for k, v in preds.items()}


def tune_knn(X_tr, y_tr, X_val, y_val, num_classes, k_list, temperature, device):
    """Choose k (and weighted vs. majority vote) on the validation split."""
    scores = {}
    for weighted in (True, False):
        preds = knn_predict(X_tr, y_tr, X_val, num_classes, k_list, temperature, weighted, device=device)
        for k, p in preds.items():
            scores[(k, weighted)] = float((p == y_val).mean())
    for k in k_list:
        print(f"  k={k:<4d} val top-1  weighted {scores[(k, True)]:.4f} | majority {scores[(k, False)]:.4f}")
    best = max(scores, key=scores.get)
    return best, scores


# ==== SECTION: pk_run ====
PK_DEFAULT_CONFIG = dict(
    dataset="imagenette",       # cifar10 | cifar100 | imagenette | imagenet30
    model="vitb14",             # must match the fine-tuning runs
    registers=False,
    head_input="cls",           # "cls" or "cls+avg"
    img_size=224,
    batch_size=128,             # feature extraction batch size
    num_workers=4,
    use_amp=True,
    val_fraction=0.1,           # part of TRAIN used to choose hyper-parameters
    probe_epochs=100,
    lr_grid=(1e-4, 1e-3, 1e-2),
    wd_grid=(0.0, 1e-4),
    k_list=(1, 5, 10, 20, 50, 100, 200),
    knn_temperature=0.07,
    seed=0,
    data_root="data",
    imagenet30_root=None,
    cache_dir="features",
    summary_csv="results/summary_probe_knn.csv",
    out_dir="runs_partner",
    methods=("probe", "knn"),
    extract_only=False,         # only compute + cache features (the GPU part), then stop
    smoke_test=False,
)


def run_probe_knn(cfg: dict) -> list:
    cfg = {**PK_DEFAULT_CONFIG, **cfg}
    if cfg["smoke_test"]:
        cfg.update(batch_size=16, num_workers=0, probe_epochs=5, lr_grid=(1e-3,), wd_grid=(0.0,),
                   k_list=(1, 5, 10))
    set_seed(cfg["seed"])
    device = get_device()
    print(f"Device: {device}")

    # 1) features (cached after the first time)
    t0 = time.time()
    tr, backbone = get_features(cfg, "train")
    te, _ = get_features(cfg, "test", backbone)
    extract_time = time.time() - t0
    del backbone
    if cfg["extract_only"]:
        print(f"features ready in {extract_time / 60:.1f} min")
        return []

    X_all, y_all = make_features(tr, cfg["head_input"]), tr["labels"]
    X_te, y_te = make_features(te, cfg["head_input"]), te["labels"]
    X_tr, X_val, y_tr, y_val = split_train_val(X_all, y_all, cfg["val_fraction"], cfg["seed"])
    num_classes = NUM_CLASSES[cfg["dataset"]]
    print(f"train {X_tr.shape} | val {X_val.shape} | test {X_te.shape} | classes {num_classes}")

    model_tag = cfg["model"] + ("_reg" if cfg["registers"] else "")
    base = {"dataset": cfg["dataset"], "model": model_tag, "head_input": cfg["head_input"], "seed": cfg["seed"]}
    stamp = lambda: datetime.now().isoformat(timespec="seconds")
    results, details = [], {}

    # 2) linear probe
    if "probe" in cfg["methods"]:
        print("Linear probe, choosing lr / weight decay on the validation split:")
        (lr, wd), scores = tune_linear_probe(X_tr, y_tr, X_val, y_val, num_classes, cfg["lr_grid"],
                                             cfg["wd_grid"], cfg["probe_epochs"], device, cfg["seed"])
        t0 = time.time()
        probe = train_linear_probe(X_all, y_all, num_classes, lr, wd, cfg["probe_epochs"], device=device,
                                   seed=cfg["seed"])
        fit_time = time.time() - t0
        acc = linear_probe_accuracy(probe, X_te, y_te, device)
        print(f"Linear probe (lr={lr}, wd={wd}) -> TEST top-1 {acc['top1']:.4f}  top-5 {acc['top5']:.4f}")
        results.append({**base, "method": "linear_probe", "test_top1": round(acc["top1"], 5),
                        "test_top5": round(acc["top5"], 5), "hparams": f"lr={lr};wd={wd}",
                        "val_top1": round(scores[(lr, wd)], 5), "fit_time_min": round(fit_time / 60, 3),
                        "extract_time_min": round(extract_time / 60, 2), "timestamp": stamp()})
        details["probe_val_scores"] = {f"lr={a};wd={b}": s for (a, b), s in scores.items()}

    # 3) kNN
    if "knn" in cfg["methods"]:
        print("kNN, choosing k on the validation split:")
        (k, weighted), scores = tune_knn(X_tr, y_tr, X_val, y_val, num_classes, cfg["k_list"],
                                         cfg["knn_temperature"], device)
        t0 = time.time()
        # final model: memory = ALL training features, queries = test
        all_k = knn_predict(X_all, y_all, X_te, num_classes, cfg["k_list"], cfg["knn_temperature"], weighted,
                            device=device)
        pred_time = time.time() - t0
        acc = float((all_k[k] == y_te).mean())
        print(f"kNN (k={k}, {'weighted' if weighted else 'majority'}) -> TEST top-1 {acc:.4f}")
        results.append({**base, "method": "knn", "test_top1": round(acc, 5), "test_top5": "",
                        "hparams": f"k={k};{'weighted' if weighted else 'majority'};T={cfg['knn_temperature']}",
                        "val_top1": round(scores[(k, weighted)], 5), "fit_time_min": round(pred_time / 60, 3),
                        "extract_time_min": round(extract_time / 60, 2), "timestamp": stamp()})
        details["knn_val_scores"] = {f"k={a};{'weighted' if b else 'majority'}": s for (a, b), s in scores.items()}
        # Test accuracy for EVERY k, for an "accuracy vs. k" plot in the report ONLY.
        # The reported number is the one at the k chosen on validation above.
        details["knn_test_by_k_for_plots_only"] = {kk: float((p == y_te).mean()) for kk, p in all_k.items()}

    if not cfg["smoke_test"]:
        for r in results:
            append_summary(r, cfg["summary_csv"])
        out = Path(cfg["out_dir"]) / f"probe_knn_{cfg['dataset']}_{model_tag}_{cfg['head_input']}_seed{cfg['seed']}_{datetime.now():%Y%m%d-%H%M%S}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"config": cfg, "results": results, "details": details}, indent=2, default=str))
        print(f"saved -> {cfg['summary_csv']} and {out}")
    return results


# ==== SECTION: pk_cli ====
def parse_args() -> dict:
    p = argparse.ArgumentParser(description="Linear probe + kNN on frozen DINOv2 features.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    d = PK_DEFAULT_CONFIG
    p.add_argument("--dataset", default=d["dataset"], choices=list(NUM_CLASSES))
    p.add_argument("--model", default=d["model"], choices=list(EMBED_DIM))
    p.add_argument("--registers", action="store_true")
    p.add_argument("--head-input", default=d["head_input"], choices=["cls", "cls+avg"])
    p.add_argument("--batch-size", type=int, default=d["batch_size"])
    p.add_argument("--num-workers", type=int, default=d["num_workers"])
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--val-fraction", type=float, default=d["val_fraction"])
    p.add_argument("--probe-epochs", type=int, default=d["probe_epochs"])
    p.add_argument("--lr-grid", type=float, nargs="+", default=list(d["lr_grid"]))
    p.add_argument("--wd-grid", type=float, nargs="+", default=list(d["wd_grid"]))
    p.add_argument("--k-list", type=int, nargs="+", default=list(d["k_list"]))
    p.add_argument("--knn-temperature", type=float, default=d["knn_temperature"])
    p.add_argument("--methods", nargs="+", default=list(d["methods"]), choices=["probe", "knn"])
    p.add_argument("--extract-only", action="store_true", help="only compute and cache the features")
    p.add_argument("--seed", type=int, default=d["seed"])
    p.add_argument("--data-root", default=d["data_root"])
    p.add_argument("--imagenet30-root", default=d["imagenet30_root"])
    p.add_argument("--cache-dir", default=d["cache_dir"])
    p.add_argument("--summary-csv", default=d["summary_csv"])
    p.add_argument("--smoke-test", action="store_true")
    a = vars(p.parse_args())
    a["use_amp"] = not a.pop("no_amp")
    for key in ("lr_grid", "wd_grid", "k_list", "methods"):
        a[key] = tuple(a[key])
    return a


if __name__ == "__main__":
    run_probe_knn(parse_args())
