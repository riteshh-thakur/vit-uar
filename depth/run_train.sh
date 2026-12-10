#!/bin/bash
# Train ViT-Depth on one GPU in the background.
#   GPU=2 ./depth/run_train.sh                       full run (25 epochs), then test of best.pth and last.pth
#   GPU=2 SMOKE=1 ./depth/run_train.sh               smoke run: 500 iterations + validation on 200 images, no test
#   CONFIG=depth/configs/vit_uwa_tiny_depth_flsea.py GPU=2 ./depth/run_train.sh   same-head ViT-UWA-T baseline
# Output: work_dirs/<config name>[_smoke]/ (train.log, val.jsonl, best.pth, last.pth, test_results.txt).
# Stop: kill the tools/train.py process; rerunning the same command resumes from last.pth.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd); cd "$HERE"
PY=${PY:-$([ -x "$HERE/../.env/bin/python" ] && echo "$HERE/../.env/bin/python" || echo python)}
CONFIG=${CONFIG:-depth/configs/vit_depth_tiny_flsea.py}
GPU=${GPU:-2}
NAME=$(basename "$CONFIG" .py)
export CUDA_VISIBLE_DEVICES=$GPU
if [ "${SMOKE:-0}" = 1 ]; then
  WORK=work_dirs/${NAME}_smoke; mkdir -p "$WORK"
  nohup "$PY" depth/tools/train.py "$CONFIG" --work-dir "$WORK" --max-iters 500 --val-items 200 --no-test \
      > "$WORK/console.log" 2>&1 &
else
  WORK=work_dirs/$NAME; mkdir -p "$WORK"
  nohup "$PY" depth/tools/train.py "$CONFIG" --work-dir "$WORK" >> "$WORK/console.log" 2>&1 &
fi
echo "started on GPU $GPU (pid $!), log: $HERE/$WORK/train.log"
