#!/usr/bin/env bash
# Fine-tune DINOv2 ViT-B/14 on all four datasets with 3 seeds (RTX 5070).
# Rough total: 3 seeds x ~1.5-2 h = ~5-6 h of GPU time. Results -> results/summary.csv
# ImageNet-30 has to be downloaded by hand first (README section 3); it is skipped if missing.
set -e
MODEL=${MODEL:-vitb14}
EPOCHS=${EPOCHS:-10}

for SEED in 0 1 2; do
  for DATASET in imagenette cifar10 cifar100 imagenet30; do
    if [ "$DATASET" = "imagenet30" ] && [ ! -d data/imagenet-30 ] && [ -z "$IMAGENET30_ROOT" ]; then
      echo "skipping imagenet30 (data/imagenet-30 not found)"; continue
    fi
    echo "=== $DATASET  $MODEL  seed $SEED ==="
    python finetune_dinov2.py --dataset "$DATASET" --model "$MODEL" --epochs "$EPOCHS" --seed "$SEED" \
      ${IMAGENET30_ROOT:+--imagenet30-root "$IMAGENET30_ROOT"}
  done
done
