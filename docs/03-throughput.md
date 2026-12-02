# 03 · G1 吞吐与显存实测

环境：`pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`，torch 2.6.0+cu124，transformers 5.25.0，1×RTX 3090 24GB（驱动 550.54.15，96 核 / 503GB 内存）。
脚本：`code/scripts/bench.py`。产物：`runs/_template` 之外的 `runs/20261202-1230-g1/`（本仓库未附带完整 run，仅保留 metrics 摘要）。

## 加载

| 项 | 值 |
|---|---|
| 权重 | 51 文件 / 15,605,677,626 B（14.53 GB） |
| 加载耗时 | 14.1 s |
| 加载后显存 | 14.4 GiB |
| dtype | bfloat16（强制；fp16 → NaN） |

## 单样本

| 项 | 值 |
|---|---|
| 输出长度（自然收尾） | 922 token |
| 耗时 | 65.2 s |
| 速度 | **14–16 tok/s** |
| 峰值显存 | 15,892 MiB（66%） |

922 token ≈ 460 条 = 230 对 `+GENE −GENE`。

## 并行与上限

| 配置 | token | 耗时 | 速度 | 备注 |
|---|---|---|---|---|
| 4 并发 | 4×922 | 62.9 s | **58.6 tok/s** | 每细胞 8.7–33.3 s |
| 强制 8,192 × 4 | 32,768 | 555.7 s | 59.0 tok/s | 唯一率 0.892，长尾重复 0.142 |
| 4,096 × 3 | 12,288 | 292.6 s | 42.0 tok/s | 2/3 撞顶 |
| 6,144 × 3 | 18,432 | 412.0 s | 44.7 tok/s | 0/3 撞顶 |
| 8,192 × 3 | 24,576 | 877.8 s | **28.0 tok/s** | 0/3 撞顶，但速度掉一半 |

**观察**：GPU 利用率 99%，功耗只有 207 W / 350 W → 显存带宽与自回归解码是瓶颈；加 batch 有效（14→58 tok/s），长序列会反噬（8K 档掉到 28 tok/s）。

## 结论

- 1×3090 足够跑单细胞推理，但**不适合做批量虚拟筛选**（10 万化合物 × 10 采样 ≈ 数百 GPU·小时）。
- 提吞吐的优先级：batch（已验证 4×）> 投机解码 > 量化（8-bit 无必要，权重已只占 15 GB）。
- 显存安全线：16K 上下文 + batch 4 预计 22 GB 左右，24 GB 卡勉强；A10G（24GB）会 OOM —— 这点与立项答辩里的「A10G OOM」判断一致。

## 复现命令

```bash
python code/scripts/bench.py --model /work/weights --samples 4 --budget 2048
python code/scripts/bench.py --model /work/weights --samples 4 --budget 2048 --force-new-tokens 8192
```

`--force-new-tokens` 会把生成长度钉死（不看 eos），用来测上限与重复率；默认档让模型自然收尾。
