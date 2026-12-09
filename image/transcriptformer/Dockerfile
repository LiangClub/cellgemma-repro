# TranscriptFormer v0.6.0 inference image
#
# Reproduces 172.16.50.43/liangyu/transcriptformer:v0.6.0
# Base image is already present on 212box (pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime),
# so no large pull is needed.
#
# NOTE 1: TranscriptFormer v0.6.0 declares torch==2.5.1, but its code runs fine on the
#         base image's torch 2.6.0+cu124 (verified: import + full inference pass).
# NOTE 2: the runtime base has no C compiler, so torch.compile / inductor cannot build
#         triton helpers -> TORCHDYNAMO_DISABLE=1 forces eager mode (verified working).
# NOTE 3: the v0.6.0 source tree must be baked in; GitHub clone from inside the box is
#         unreliable. Fetch it on the host with codeload tarball, then:
#           curl -sSL https://codeload.github.com/czi-ai/transcriptformer/tar.gz/refs/tags/v0.6.0 \
#             | tar xz -C .   # -> ./transcriptformer-0.6.0
#
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/transcriptformer/src \
    TORCHDYNAMO_DISABLE=1 \
    HF_HOME=/work/cache/huggingface \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_DEFAULT_TIMEOUT=120

WORKDIR /work

RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates vim less htop procps \
    && rm -rf /var/lib/apt/lists/*

# v0.6.0 source tree (pre-fetched next to this Dockerfile)
COPY transcriptformer-0.6.0 /opt/transcriptformer

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# CLI entrypoint: the package ships no __main__ and `pip install -e .` needs hatchling,
# so a 4-line wrapper that prepends the source tree to sys.path is the cheapest route.
COPY transcriptformer /usr/local/bin/transcriptformer
RUN chmod +x /usr/local/bin/transcriptformer

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]
