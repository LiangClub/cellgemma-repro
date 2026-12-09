# TranscriptFormer v0.6.0 推理镜像

`172.16.50.43/liangyu/transcriptformer:v0.6.0`（6.95 GB，212box 本地已构建）

参考 `image/Dockerfile`（CellGemma）的同一套约定：基座复用本机已有的
`pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`，`/work` 作为数据与权重挂载点。

## 为什么需要镜像

TranscriptFormer 官方声明 `torch==2.5.1`、Python ≥3.11，但它的 v0.6.0 源码在基座的
torch 2.6.0+cu124 上可以正常跑通（已用 200 细胞 smoke + 23k 细胞正式推理验证）。
相比在 conda env 里装，镜像的好处是：依赖一次固定、换机器只 `docker load`、
不会被 `scvi_env` 里其它包的版本漂移污染。

## 三个必须知道的坑

1. **源码不能用 `pip install`**：pyproject 里写的是 `torch==2.13.0`（不存在的版本号），
   `pip install transcriptformer` 会把 torch 拉坏。必须 `--no-deps` 或直接 `PYTHONPATH`。
   本镜像把源码放在 `/opt/transcriptformer`，用 `PYTHONPATH` 暴露。
2. **没有 CLI 入口**：包内没有 `__main__`，`python -m transcriptformer.cli` 跑不起来；
   `pip install -e .` 又要 hatchling。镜像里放了一个 4 行 shim
   `/usr/local/bin/transcriptformer`，`transcriptformer inference ...` 直接可用。
3. **基座没有 C 编译器**：torch.compile / inductor 找不到 `gcc` 会抛
   `BackendCompilerFailed: Failed to find C compiler`。镜像默认
   `TORCHDYNAMO_DISABLE=1` 走 eager，速度够用（batch 8 约 0.77 it/s ≈ 6.2 细胞/s）。

## 输入数据要求

- AnnData 的 `X` 为**未归一化 counts**（`--use-raw false` 时读 `X`）；
- `var` 里要有 Ensembl ID 列（默认列名 `ensembl_id`），形如 `ENSG00000141510`，
  带版本号后缀会自动去掉；
- `obs` 里必须有 **`assay`** 列（模型 `aux_cols="assay"`，缺失会直接
  `KeyError: 'assay'`），取值需在 `vocabs/assay_vocab.json` 的 40 个词里，
  常用 `10x 3' transcription profiling`（id=2）、`10x 3' v3`（id=31）。
- 每细胞最多 2047 个基因进入模型（超出按表达量取 top），`clip_counts=30`。

## 权重

`/work/tf_ckpt/tf_sapiens/`：`model_weights.pt`（1.72 GB）+ `config.json` +
`vocabs/homo_sapiens_gene.h5`（23,823 个 ENSG）+ `vocabs/assay_vocab.json`。

注意：`config.json` 里若残留 `compile_block_mask` 键需要删掉——那是 main 分支
新增的字段，v0.6.0 的 `ModelConfig` 没有它，留着会 `ConfigAttributeError`。

## 用法

```bash
# 交互
docker run --rm -it --gpus all -v /work:/work \
  172.16.50.43/liangyu/transcriptformer:v0.6.0 bash

# 推理
docker run --rm --gpus all -e TF_SKIP_BANNER=1 -v /work:/work \
  172.16.50.43/liangyu/transcriptformer:v0.6.0 \
  transcriptformer inference \
    --checkpoint-path /work/tf_ckpt/tf_sapiens \
    --data-file /work/tf_sub24k.h5ad \
    --output-path /work/tf_out_sub \
    --batch-size 8 --precision 16-mixed --remove-duplicate-genes \
    --use-raw false --clip-counts 30 --n-data-workers 2
```

输出：`<output-path>/embeddings.h5ad`，`obsm["embeddings"]` 形状 (细胞数, 2048)，
float32，均值≈0、标准差≈0.43（16-mixed 精度）。

## 性能基线（RTX 3090 24 GB）

| batch | 结果 |
|---|---|
| 8 | 0.77 it/s，约 6.2 细胞/s，显存 ~16.7 GB |
| 16 | CUDA OOM |
| 24 | CUDA OOM |

23,166 细胞约 62 min；96,733 细胞约 4.3 h。

## 构建记录

镜像实际是用 `docker run` + `docker exec pip install` + `docker commit` 产出的
（`docker build` 在本机被外部杀掉两次，exit 137，非真 OOM）。
`Dockerfile` 是等价的单次构建配方，内容与最终镜像一致；重建时若再被系统杀，
改用同样的 run/exec/commit 三段式即可。

依赖固定见 `requirements.txt`，其中 `psutil==5.9.8`（不是 pyproject 写的 `5.9`：
5.9 没有 cp311 wheel，基座无 gcc 会编译失败）。
