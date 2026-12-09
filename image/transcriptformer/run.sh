#!/usr/bin/env bash
# 运行 TranscriptFormer 推理容器
#
#   ./run.sh                                  # 交互 shell
#   ./run.sh transcriptformer --help          # 查看 CLI
#   ./run.sh transcriptformer inference \
#       --checkpoint-path /work/tf_ckpt/tf_sapiens \
#       --data-file /work/tf_sub24k.h5ad \
#       --output-path /work/tf_out_sub \
#       --batch-size 8 --precision 16-mixed --remove-duplicate-genes \
#       --use-raw false --clip-counts 30 --n-data-workers 2
#
# 约定：宿主 /work 挂到容器 /work；权重放在 /work/tf_ckpt/tf_sapiens。
set -euo pipefail
TAG="${TAG:-172.16.50.43/liangyu/transcriptformer:v0.6.0}"
NAME="${NAME:-tf}"
WORK="${WORK:-/work}"
GPUS="${GPUS:-all}"

TTY_FLAG="-i"; [ -t 0 ] && TTY_FLAG="-it"
exec docker run --rm $TTY_FLAG \
  --name "$NAME" --gpus "$GPUS" --ipc=host --shm-size=8g \
  -e TORCHDYNAMO_DISABLE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$WORK":"$WORK" -w "$WORK" \
  "$TAG" "${@:-bash}"
