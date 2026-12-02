"""CellGemma 虚拟细胞产品：评测与验收工具包。

模块
----
metrics    : 论文口径的指标实现（Pearson Δ / DEG R² / Overlap / NR / bootstrap）
output_qa  : 输出契约与稳定性检查（长尾重复、方向反转、靶基因召回、采样一致性）

不依赖 torch —— 指标层可以在没有 GPU、没有权重的机器上跑，方便 CI 回归。
"""

__version__ = "0.1.0"
