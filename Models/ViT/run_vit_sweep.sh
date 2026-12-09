#!/bin/bash
# Learning-rate sweep. Does NOT touch train_vit.py or $PROJECT/vit_results.
# Each LR writes to its own folder: $PROJECT/vit_sweep/lr_<LR>/
# nohup bash run_vit_sweep.sh > vit_sweep_nohup.log 2>&1 &
# Ran this on NVIDIA L4 GPU

PROJECT=/shareddata/shreya/vit
export DATA_ROOT=$PROJECT
export HF_HOME=$PROJECT/hf_cache
export NUM_WORKERS=8
SWEEP_DIR=$PROJECT/vit_sweep

# LRs to try (override: LRS="1e-5 5e-5" bash run_vit_sweep.sh)
LRS=${LRS:-"1e-5 2e-5 3e-5 5e-5 1e-4"}

# Use ONE GPU: the one with the most free memory (the box is shared).
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free \
    --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
fi
echo "Using GPU(s): $CUDA_VISIBLE_DEVICES"

source $PROJECT/venv/bin/activate
mkdir -p "$SWEEP_DIR"
cd "$PROJECT"

for lr in $LRS; do
  export LR=$lr
  export OUT_DIR=$SWEEP_DIR/lr_$lr
  mkdir -p "$OUT_DIR"
  echo "===== LR=$lr -> $OUT_DIR ====="
  python -u train_vit_sweep.py 2>&1 | tee "$OUT_DIR/train.log"
done

echo
echo "===== Sweep summary (validation macro F1) ====="
python - << PY
import json, glob
rows = [json.load(open(p)) for p in glob.glob("$SWEEP_DIR/lr_*/summary.json")]
for r in sorted(rows, key=lambda r: r["lr"]):
    print(f"LR {r['lr']:<8g} best val macro F1 {r['best_val_macro_f1']:.4f} (epoch {r['best_epoch']})")
PY