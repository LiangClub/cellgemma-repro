#!/usr/bin/env bash
# 构建 CellGemma 研发镜像
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
TAG="${TAG:-172.16.50.43/liangyu/cellgemma:latest}"
BASE="${BASE:-pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime}"

echo "==> 构建 $TAG (base=$BASE)"
docker build \
  --build-arg "PIP_INDEX=${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}" \
  -t "$TAG" \
  -f "$HERE/Dockerfile" \
  "$HERE"

echo "==> 完成: $TAG"
docker images --format '{{.Repository}}:{{.Tag}}\t{{.Size}}\t{{.CreatedSince}}' | grep -E "^${TAG%%:*}" | head -3
