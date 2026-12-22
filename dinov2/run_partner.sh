#!/usr/bin/env bash
# PARTNER'S PART: linear probe + kNN on frozen DINOv2 ViT-B/14 features, all datasets (macOS / Linux).
#
#   bash run_partner.sh             all datasets
#   bash run_partner.sh cifar10     one dataset
#
# Step 1 extracts and caches the features (the only slow part, done once per dataset).
# Step 2 runs the linear probe + kNN for CLS and CLS+avg features, 3 seeds each.
# ImageNet-30 must be downloaded by hand first (PARTNER.md); it is skipped if missing.
set -e
DATASET=${1:-all}
MODEL=${MODEL:-vitb14}
if [ "$DATASET" = "all" ]; then DATASETS="imagenette cifar10 cifar100 imagenet30"; else DATASETS="$DATASET"; fi

START=$(date +%s)
for D in $DATASETS; do
  if [ "$D" = "imagenet30" ] && [ ! -d data/imagenet-30 ]; then
    echo "skipping imagenet30 (data/imagenet-30 not found, see PARTNER.md)"; continue
  fi
  echo "################ $D : extracting features ($(( ($(date +%s) - START) / 60 )) min) ################"
  python probe_knn_dinov2.py --dataset "$D" --model "$MODEL" --extract-only
  for H in cls cls+avg; do
    for S in 0 1 2; do
      echo "=== $D  $H  seed $S ==="
      python probe_knn_dinov2.py --dataset "$D" --model "$MODEL" --head-input "$H" --seed "$S"
    done
  done
done
python collect_results.py
echo "Done in $(( ($(date +%s) - START) / 60 )) min."
