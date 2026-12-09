#!/usr/bin/env bash
# 构建 TranscriptFormer v0.6.0 推理镜像
#
# 前置：本目录需存在 transcriptformer-0.6.0/ 源码树（GitHub 直连不稳，用 codeload 取）：
#   curl -sSL https://codeload.github.com/czi-ai/transcriptformer/tar.gz/refs/tags/v0.6.0 \
#     | tar xz -C .
#
# 用法：./build.sh            # 默认 tag 172.16.50.43/liangyu/transcriptformer:v0.6.0
#       TAG=... BASE=... ./build.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="${TAG:-172.16.50.43/liangyu/transcriptformer:v0.6.0}"
BASE="${BASE:-pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime}"

if [ ! -d "$HERE/transcriptformer-0.6.0" ]; then
  echo "==> 缺少源码树，正在下载 v0.6.0 tarball"
  ( cd "$HERE" && curl -sSL https://codeload.github.com/czi-ai/transcriptformer/tar.gz/refs/tags/v0.6.0 | tar xz )
fi

echo "==> 构建 $TAG (base=$BASE)"
docker build --build-arg "PIP_INDEX=${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}" \
  -t "$TAG" -f "$HERE/Dockerfile" "$HERE"

echo "==> 完成: $TAG"
docker images --format '{{.Repository}}:{{.Tag}}\t{{.Size}}' | grep transcriptformer | head -3
