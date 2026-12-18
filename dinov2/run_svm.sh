#!/usr/bin/env bash
# Bruno's SVM part on the M5 Mac, split into batches (frozen DINOv2 ViT-B/14 features).
#
#   bash run_svm.sh 1     Imagenette + CIFAR-10    linear SVM (CLS, CLS+avg) + RBF SVM (CLS)
#   bash run_svm.sh 2     CIFAR-100                linear SVM (CLS, CLS+avg) + RBF SVM (CLS)
#   bash run_svm.sh 3     ImageNet-30              linear SVM (CLS, CLS+avg) + RBF SVM (CLS)
#   bash run_svm.sh       all three
#
# Rough time per batch on the M5: 45-75 min (the first job of each dataset extracts the features,
# after that everything is cached). Check the real time after batch 1.
# Finished jobs are SKIPPED (results/summary_svm.csv), so an interrupted batch can be started again.
# ImageNet-30 must be downloaded by hand first; it is skipped if missing.
set -e
cd "$(dirname "$0")"
BATCH=${1:-all}
MODEL=${MODEL:-vitb14}

batch_jobs() {   # entries "dataset:head_input:methods" (methods comma-separated)
  case "$1" in
    1) echo "imagenette:cls:linear,rbf imagenette:cls+avg:linear cifar10:cls:linear,rbf cifar10:cls+avg:linear" ;;
    2) echo "cifar100:cls:linear,rbf cifar100:cls+avg:linear" ;;
    3) echo "imagenet30:cls:linear,rbf imagenet30:cls+avg:linear" ;;
    *) echo "Unknown batch '$1'. Use 1, 2, 3 or all." >&2; exit 1 ;;
  esac
}

if [ "$BATCH" = "all" ]; then SELECTED="1 2 3"; else SELECTED="$BATCH"; fi
START=$(date +%s)
for B in $SELECTED; do
  JOBS=$(batch_jobs "$B")
  echo "################ SVM BATCH $B ################"
  for JOB in $JOBS; do
    IFS=":" read -r DATASET HEAD METHODS <<< "$JOB"
    if [ "$DATASET" = "imagenet30" ] && [ ! -d data/imagenet-30 ]; then
      echo "skipping imagenet30 (data/imagenet-30 not found)"; continue
    fi
    echo "=== $DATASET  $HEAD  ${METHODS//,/ + }  ($(( ($(date +%s) - START) / 60 )) min into this session) ==="
    # shellcheck disable=SC2086
    python svm_dinov2.py --dataset "$DATASET" --model "$MODEL" --head-input "$HEAD" \
      --methods ${METHODS//,/ } --skip-if-done
  done
done
echo "Done in $(( ($(date +%s) - START) / 60 )) min."
