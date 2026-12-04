#!/usr/bin/env bash
# 启动/进入 CellGemma 研发容器
#   ./run.sh            进入交互 shell
#   ./run.sh python ... 在容器里执行命令
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
TAG="${TAG:-172.16.50.43/liangyu/cellgemma:latest}"
NAME="${NAME:-cellgemma}"
GPUS="${GPUS:-all}"

mkdir -p "$ROOT"/{model/weights,model/decoders,model/decoders_custom,data/raw,data/curated,data/samples,projects/_template,projects/reproduction/runs,projects/drug-response,projects/finetune,docs/figures,logs,code}

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "==> 容器 $NAME 已在运行，直�?exec"
  else
    echo "==> 启动已停止的容器 $NAME"
    docker start "$NAME" >/dev/null
  fi
  exec docker exec -i -e USE_HUB_KERNELS=NO -w /work "$NAME" "${@:-bash}"
fi

echo "==> 新建容器 $NAME (tag=$TAG, gpus=$GPUS)"
TTY_FLAG="-i"; [ -t 0 ] && TTY_FLAG="-it"
exec docker run --rm \
  --name "$NAME" \
  --gpus "$GPUS" \
  --ipc=host \
  --shm-size=8g \
  -u "$(id -u):$(id -g)" \
  -e HOME=/tmp/home \
  -e PYTHONPATH=/work/code \
  -e USE_HUB_KERNELS=NO \
  -v "$ROOT":/work \
  -w /work \
  "$TAG" "${@:-bash}"
