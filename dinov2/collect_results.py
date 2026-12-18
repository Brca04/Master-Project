"""
collect_results.py -- merge every method's results into ONE comparison table.

Reads (whichever exist):
    results/summary.csv            full fine-tuning        (finetune_dinov2.py)
    results/summary_svm.csv        linear / RBF SVM         (svm_dinov2.py)
    results/summary_probe_knn.csv  linear probe + kNN       (probe_knn_dinov2.py)

Writes:
    results/final_table.csv  and  results/final_table.md
    -> test top-1 accuracy, mean +- std over seeds, one row per method, one column per dataset.

    python collect_results.py                  # CLS features (default)
    python collect_results.py --head-input cls+avg
"""
import argparse
from pathlib import Path

import pandas as pd

FILES = ["summary.csv", "summary_svm.csv", "summary_probe_knn.csv"]
METHOD_ORDER = ["finetune", "linear_probe", "svm_linear", "svm_rbf", "knn"]
DATASET_ORDER = ["cifar10", "cifar100", "imagenette", "imagenet30"]


def load_all(results_dir: Path) -> pd.DataFrame:
    frames = []
    for name in FILES:
        p = results_dir / name
        if p.exists():
            df = pd.read_csv(p)
            frames.append(df[[c for c in ("method", "dataset", "model", "head_input", "seed", "test_top1") if c in df]])
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    # if the same run was logged twice (e.g. re-run by hand), keep the last one
    return df.drop_duplicates(subset=["method", "dataset", "model", "head_input", "seed"], keep="last")


def build_table(df: pd.DataFrame, head_input: str, model: str) -> pd.DataFrame:
    d = df[(df["head_input"] == head_input) & (df["model"] == model)]
    g = d.groupby(["method", "dataset"])["test_top1"].agg(["mean", "std", "count"]).reset_index()
    g["cell"] = g.apply(lambda r: f"{100 * r['mean']:.2f}"
                        + (f" ± {100 * r['std']:.2f}" if r["count"] > 1 else "")
                        + f" (n={int(r['count'])})", axis=1)
    t = g.pivot(index="method", columns="dataset", values="cell")
    t = t.reindex(index=[m for m in METHOD_ORDER if m in t.index] + [m for m in t.index if m not in METHOD_ORDER],
                  columns=[c for c in DATASET_ORDER if c in t.columns])
    return t.fillna("–")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--head-input", default="cls", choices=["cls", "cls+avg"])
    ap.add_argument("--model", default="vitb14")
    a = ap.parse_args()
    rd = Path(a.results_dir)
    df = load_all(rd)
    if df.empty:
        print("No results yet in", rd)
        return
    t = build_table(df, a.head_input, a.model)
    print(f"\nDINOv2 {a.model}, features: {a.head_input}  -  test top-1 accuracy % (mean ± std over seeds)\n")
    print(t.to_string())
    rd.mkdir(exist_ok=True)
    t.to_csv(rd / "final_table.csv")
    # markdown table written by hand (pandas' to_markdown needs an extra package)
    header = "| method | " + " | ".join(t.columns) + " |"
    sep = "|---|" + "---|" * len(t.columns)
    rows = [f"| {m} | " + " | ".join(t.loc[m]) + " |" for m in t.index]
    (rd / "final_table.md").write_text("\n".join([header, sep, *rows]) + "\n")
    print(f"\nsaved {rd / 'final_table.csv'} and {rd / 'final_table.md'}")


if __name__ == "__main__":
    main()
