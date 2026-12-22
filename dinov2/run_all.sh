#!/usr/bin/env bash
# Fine-tune DINOv2 ViT-B/14 on all datasets x 3 seeds, split into 4 batches of ~1.5 h (Linux).
# Same batches as run_all.ps1:
#   bash run_all.sh 1    ImageNet-30 seeds 0,1,2                       (~1 h 25 min)
#   bash run_all.sh 2    Imagenette seeds 0,1,2 + CIFAR-10 seeds 0,1   (~1 h 35 min)
#   bash run_all.sh 3    CIFAR-10 seed 2 + CIFAR-100 seed 0            (~1 h 15 min)
#   bash run_all.sh 4    CIFAR-100 seeds 1,2                           (~1 h 15 min)
#   bash run_all.sh      all four
# Finished runs are SKIPPED, so an interrupted batch can simply be started again.
set -e
BATCH=${1:-all}
MODEL=${MODEL:-vitb14}
EPOCHS=${EPOCHS:-10}

batch_jobs() {   # prints "dataset:seed" entries
  case "$1" in
    1) echo "imagenet30:0 imagenet30:1 imagenet30:2" ;;
    2) echo "imagenette:0 imagenette:1 imagenette:2 cifar10:0 cifar10:1" ;;
    3) echo "cifar10:2 cifar100:0" ;;
    4) echo "cifar100:1 cifar100:2" ;;
    *) echo "Unknown batch '$1'. Use 1, 2, 3, 4 or all." >&2; exit 1 ;;
  esac
}

if [ "$BATCH" = "all" ]; then SELECTED="1 2 3 4"; else SELECTED="$BATCH"; fi
START=$(date +%s)
for B in $SELECTED; do
  JOBS=$(batch_jobs "$B")
  echo "################ BATCH $B : $JOBS ################"
  for JOB in $JOBS; do
    DATASET=${JOB%%:*}; SEED=${JOB##*:}
    if [ "$DATASET" = "imagenet30" ] && [ ! -d data/imagenet-30 ] && [ -z "$IMAGENET30_ROOT" ]; then
      echo "skipping imagenet30 (data/imagenet-30 not found)"; continue
    fi
    echo "=== $DATASET  $MODEL  seed $SEED  ($(( ($(date +%s) - START) / 60 )) min into this session) ==="
    python finetune_dinov2.py --dataset "$DATASET" --model "$MODEL" --epochs "$EPOCHS" --seed "$SEED" --skip-if-done \
      ${IMAGENET30_ROOT:+--imagenet30-root "$IMAGENET30_ROOT"}
  done
done
echo "Done in $(( ($(date +%s) - START) / 60 )) min."
