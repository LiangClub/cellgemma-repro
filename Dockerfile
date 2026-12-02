# torch 2.6.0 + CUDA 12.4 运行时（本地复用 pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime）
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    USE_HUB_KERNELS=NO \
    HF_HOME=/work/cache/huggingface \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

WORKDIR /work

RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates vim less htop \
    && rm -rf /var/lib/apt/lists/*

# transformers 5.25 起默认拉 kernels-community 并校验发布者信任，国内会失败；锁版本同时关掉
# 注意：--no-cache-dir 避免把 3GB 安装包留在镜像层
RUN pip install --no-cache-dir \
        "transformers==5.25.0" "accelerate>=1.0" "safetensors>=0.4" \
        "sentencepiece>=0.2" "tokenizers>=0.20" \
        numpy scipy pandas requests

COPY code /work/code
COPY data /work/data

ENTRYPOINT ["bash"]
CMD ["-lc", "python -m cellgemma_qa.selftest && python code/tests/test_decoder_semantics.py"]
