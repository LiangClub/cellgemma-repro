"""ExpressionDecoder：把「排序残差基因列表」还原成连续表达谱（纯 numpy，无 torch）。

逐字实现论文 M.1.3 / 式 M.9：

    输入  f_g ∈ R^12 = [sign, rank, N_up, N_down, one-hot(task, 8)]
          x   = [f_g, x_base,g] ∈ R^13
    MLP   BatchNorm1d(13) → Linear(13,32) → ReLU → Linear(32,32) → ReLU
          → Linear(32,32) → ReLU → Linear(32,1) 得到 δ̃_raw
    边界  δ̂ = δ̃_raw                                        if δ̃_raw > 0
          δ̂ = (x_base+ε) · ( exp(δ̃_raw/(x_base+ε)) − 1 )    if δ̃_raw ≤ 0   (M.9, ε=1e-6)
    输出  y = x_base + δ̂  （保证 y ≥ 0）

**BN 只过一次**（重要，2026-12 核查确认）：官方 model card 的参考实现是

    self.bn0 = nn.BatchNorm1d(input_dim + 1)
    layers = [self.bn0, Linear, ReLU, ...]
    self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))
    forward: x = self.mlp(cat([features, ctrl], 1))

同一个 `bn0` 对象被同时注册成 `bn0`（独立名）与 `mlp.0`（Sequential 内），所以
state_dict 里两处参数**逐元素相同**；前向只走 Sequential 内的那一次。早先的实现把
两个 BatchNorm 连续用了两次，等效缩放把 rank/N_up/N_down 三个基因特异维压到 1e-5 量级，
输出只剩 sign/task/x_base 决定 —— 这正是“δ 与基因几乎无关”的根因。
`_forward_raw` 现在按参数指纹去重，重复 BN 只生效一次。

两个必须注意的实现细节：

1. **同一基因重复出现时，后出现的覆盖先出现的**（与模型卡 reconstruct 语义一致）。
   顺序必须保留生成顺序，不能先 set() 去重——去重会改变覆盖关系。
2. 列表里没出现的基因 δ̂=0，保持 x_base 不变（不是保持 x_ctrl）。

x_base 的取法取决于任务模式（论文原文）：
  - standard prediction（预测全谱）：x_base = x_ctrl
  - residual prediction（预测残差）：x_base = max(0, x_ctrl + Δ̄)
本类不管这个选择，由调用方传入，避免"猜错模式"。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .safetensors_io import read_safetensors

__all__ = ["Decoder", "EPS", "N_FEATURES"]

EPS = 1e-6
N_FEATURES = 13  # 12 维序列特征 + 1 维基线表达

#: 8 维 task one-hot 的语义。
#: **索引 7 = 「mean-shift 残差」任务**，高置信：官方 model card 的参考实现
#: `reconstruct()` 里写死 `task_oh = [0.0] * 7 + [1.0]`，注释为 "mean_global residual task"。
#: 其余索引是数据集相关的其它先验，只有被训练过的索引才能用：k562 的
#: `bn0.running_var` 在 3/4/5/6 维上为 0（训练中从未出现），喂进去会被
#: 1/sqrt(1e-5)≈316× 放大而饱和，输出无意义。校验见 docs/21-*。
TASK_ONEHOT_GUESS = {
    ("mean_global", "residual"): 7,   # 官方参考实现，高置信
    ("unconditioned", "standard"): 0,
    ("unconditioned", "residual"): 1,
    ("perturbation", "standard"): 2,
}



class Decoder:
    """单数据集 ExpressionDecoder。"""

    def __init__(self, params: dict[str, np.ndarray], config: dict | None = None, eps: float = 1e-5):
        self.params = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
        self.config = config or {}
        self.bn_eps = float(self.config.get("batchnorm_eps", eps))
        self._layers = self._build()

    # ------------------------------------------------------------------ 加载
    @classmethod
    def from_dir(cls, directory: str | Path) -> "Decoder":
        """从 decoders/<dataset>/ 加载（模型卡里的 weights + config）。"""
        d = Path(directory)
        st = next(iter(sorted(d.glob("*.safetensors"))), None)
        if st is None:
            raise FileNotFoundError(f"{d} 下没有 .safetensors")
        cfg = None
        cfg_path = d / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cls(read_safetensors(st), cfg)

    # ------------------------------------------------------------------ 结构
    def _build(self) -> list[tuple[str, dict]]:
        """把扁平 state_dict 还原成有序层列表（Linear / BatchNorm）。"""
        groups: dict[str, dict[str, np.ndarray]] = {}
        for name, arr in self.params.items():
            prefix, _, leaf = name.rpartition(".")
            groups.setdefault(prefix, {})[leaf] = arr

        def order(prefix: str) -> tuple[int, str]:
            digits = "".join(ch for ch in prefix if ch.isdigit())
            return (int(digits) if digits else 10**6, prefix)

        layers: list[tuple[str, dict]] = []
        for prefix in sorted(groups, key=order):
            g = groups[prefix]
            if "running_mean" in g:
                layers.append(("bn", g))
            elif "weight" in g and g["weight"].ndim == 2:
                layers.append(("linear", g))
            else:
                # 其它参数（如 num_batches_tracked）忽略
                continue
        if not any(kind == "linear" for kind, _ in layers):
            raise ValueError("state_dict 里找不到任何 Linear 层，无法构建 decoder")
        return layers

    def _forward_raw(self, x: np.ndarray) -> np.ndarray:
        """前向到无约束残差 δ̃（最后一层线性不加激活）。

        重复注册的同一个 BatchNorm（bn0 与 mlp.0）只生效一次：按参数指纹去重。
        见模块 docstring 里官方参考实现的说明。
        """
        h = x
        linear_count = sum(1 for kind, _ in self._layers if kind == "linear")
        seen_linear = 0
        seen_bn: list[tuple[np.ndarray, ...]] = []
        for kind, g in self._layers:
            if kind == "bn":
                fp = tuple(np.asarray(g[k]).tobytes() for k in
                           ("running_mean", "running_var", "weight", "bias") if k in g)
                if fp in seen_bn:   # 同一模块被注册两次（bn0 / mlp.0）
                    continue
                seen_bn.append(fp)
                mean = g["running_mean"]
                var = g["running_var"]
                h = (h - mean) / np.sqrt(var + self.bn_eps)
                if "weight" in g and g["weight"].ndim == 1:
                    h = h * g["weight"]
                if "bias" in g:
                    h = h + g["bias"]
                continue

            w, b = g["weight"], g.get("bias")
            if h.shape[-1] != w.shape[1]:
                raise ValueError(f"维度不匹配: 输入 {h.shape} vs Linear 权重 {w.shape}")
            h = h @ w.T
            if b is not None:
                h = h + b
            seen_linear += 1
            if seen_linear < linear_count:  # 隐层用 ReLU，输出层不加
                h = np.maximum(h, 0.0)
        return h.reshape(-1)

    # ------------------------------------------------------------------ 特征
    @staticmethod
    def encode(
        signs: np.ndarray,
        ranks: np.ndarray,
        n_up: float,
        n_down: float,
        task_index: int,
        x_base: np.ndarray,
    ) -> np.ndarray:
        """拼 13 维输入：[sign, rank, N_up, N_down, one-hot(8), x_base]。

        sign 用 **0/1**（1=上调），不是 ±1 —— 官方 model card 参考实现里
        `is_up = 1.0/0.0` 直接写入特征，且 `bn0.running_mean[0]=0.6205`、
        `var=0.23556 = p(1-p)` 正好是 Bernoulli 的方差（若是 ±1 应为 4p(1-p)≈0.94）。

        ranks 按 **1-based** 传入（reconstruct 的 rank_scope 语义），内部转成官方实现的
        0-based（参考实现用 `enumerate` 从 0 开始）。
        """
        signs = np.asarray(signs, dtype=np.float32).reshape(-1)
        ranks = np.asarray(ranks, dtype=np.float32).reshape(-1)
        n = signs.size
        if ranks.size != n or x_base.size != n:
            raise ValueError("signs / ranks / x_base 长度不一致")
        if not 0 <= task_index < 8:
            raise ValueError(f"task_index 必须在 [0,8)，收到 {task_index}")

        up = (signs > 0).astype(np.float32)  # ±1 或 0/1 都接受，统一成 1/0
        x = np.empty((n, N_FEATURES), dtype=np.float32)
        x[:, 0] = up
        x[:, 1] = ranks - 1.0
        x[:, 2] = n_up
        x[:, 3] = n_down
        x[:, 4:12] = 0.0
        x[:, 4 + task_index] = 1.0
        x[:, 12] = x_base
        return x

    @staticmethod
    def bounded_shift(raw: np.ndarray, x_base: np.ndarray, eps: float = EPS) -> np.ndarray:
        """式 M.9，逐字对齐官方参考实现：

            ctrl_safe = x_base - sign(raw)·ε
            δ̂ = raw                              if raw > 0
            δ̂ = ctrl_safe · (exp(clamp(raw/ctrl_safe, max=88)) − 1)   otherwise
            return δ̂ + ε
        """
        raw = np.asarray(raw, dtype=np.float64)
        x_base = np.asarray(x_base, dtype=np.float64)
        ctrl_safe = x_base - np.where(raw >= 0, eps, -eps)
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            exp_term = np.minimum(raw / ctrl_safe, 88.0)
            neg_delta = ctrl_safe * (np.exp(exp_term) - 1.0)
        return np.where(raw > 0, raw, neg_delta) + eps

    # ------------------------------------------------------------------ 复原
    def reconstruct(
        self,
        items: list[tuple[int, str]],
        gene_index: dict[str, int],
        x_base: np.ndarray,
        task_index: int,
        rank_scope: str = "sign",
        count_mode: str = "list",
        clamp_negative_baseline: bool = True,
        sign_clamp: bool = False,
    ) -> dict:
        """把 [(sign, gene), ...] 复原成表达谱。

        items        : 生成顺序的 (符号, 基因)。重复基因**后出现者覆盖先出现者**。
        gene_index   : {gene: column}
        x_base       : (G,) 基线表达（residual 模式传 max(0, x_ctrl+Δ̄)）
        task_index   : 8 维 one-hot 的索引，见 TASK_ONEHOT_GUESS
        rank_scope   : 'sign' = 在 up/down 各自内部排名（默认）；'all' = 全局排名
        sign_clamp   : True 时把 δ 的符号强制对齐生成列表的符号
                       （`+GENE` → δ≥0，`-GENE` → δ≤0）。社区报告：50.8% 的
                       `+GENE` 被 decoder 解成负值，加 clamp 后 Norman PearsonΔ
                       +0.5016 → +0.5560（HF discussion #9）。
        """
        x_base = np.asarray(x_base, dtype=np.float32)
        g_total = x_base.size

        # 先把列表按生成顺序映射到列，后出现覆盖先出现
        pos: dict[str, int] = {}
        sign_of: dict[str, int] = {}
        for sign, gene in items:
            gi = gene_index.get(gene)
            if gi is None:
                continue
            pos[gene] = gi           # 覆盖
            sign_of[gene] = sign

        if not pos:
            return {
                "delta": np.zeros(g_total, dtype=np.float32),
                "y_pred": x_base.copy(),
                "n_genes": 0,
                "dropped": len(items),
            }

        # 计数与排名（基于覆盖后的集合，保持生成顺序）
        ordered = [g for g in dict.fromkeys(g for _, g in items) if g in pos]
        signs = np.array([sign_of[g] for g in ordered], dtype=np.float32)
        if count_mode == "train":
            # 论文/S4：解码器训练时用的是条件级计数（BN 统计），不是列表长度
            bn = next((g for kind, g in self._layers if kind == "bn"), None)
            if bn is None or "running_mean" not in bn:
                raise ValueError("count_mode='train' 需要 BN running_mean")
            rm = np.asarray(bn["running_mean"])
            n_up, n_down = float(rm[2]), float(rm[3])
        else:
            n_up = float((signs > 0).sum())
            n_down = float((signs < 0).sum())
        if rank_scope == "sign":
            ranks = np.zeros(len(ordered), dtype=np.float32)
            for s in (1.0, -1.0):
                k = 0.0
                for i, sg in enumerate(signs):
                    if sg == s:
                        k += 1.0
                        ranks[i] = k
        elif rank_scope == "all":
            ranks = np.arange(1, len(ordered) + 1, dtype=np.float32)
        else:
            raise ValueError(f"rank_scope 只能是 'sign' 或 'all'，收到 {rank_scope}")

        cols = np.array([pos[g] for g in ordered], dtype=np.int64)
        xb = x_base[cols]
        if clamp_negative_baseline:
            xb = np.maximum(xb, 0.0)

        x = self.encode(signs, ranks, n_up, n_down, task_index, xb)
        raw = self._forward_raw(x)
        delta_hit = self.bounded_shift(raw, xb)
        if sign_clamp:
            delta_hit = np.where(signs > 0, np.maximum(delta_hit, 0.0),
                                 np.minimum(delta_hit, 0.0))

        delta = np.zeros(g_total, dtype=np.float32)
        delta[cols] = delta_hit.astype(np.float32)
        return {
            "delta": delta,
            "y_pred": (x_base + delta).astype(np.float32),
            "n_genes": len(ordered),
            "dropped": len(items) - len(ordered),
        }


if __name__ == "__main__":
    # 自检：构造 13→32→32→32→1 的假权重，写 safetensors，再加载复原
    import tempfile

    from .safetensors_io import write_safetensors_f32

    rng = np.random.default_rng(0)
    params = {
        "0.weight": rng.normal(size=(13,)),
        "0.bias": rng.normal(size=(13,)),
        "0.running_mean": rng.normal(size=(13,)),
        "0.running_var": np.abs(rng.normal(size=(13,))) + 0.5,
        "2.weight": rng.normal(0, 0.3, size=(32, 13)),
        "2.bias": np.zeros(32),
        "4.weight": rng.normal(0, 0.3, size=(32, 32)),
        "4.bias": np.zeros(32),
        "6.weight": rng.normal(0, 0.3, size=(32, 32)),
        "6.bias": np.zeros(32),
        "8.weight": rng.normal(0, 0.3, size=(1, 32)),
        "8.bias": np.zeros(1),
    }
    with tempfile.TemporaryDirectory() as td:
        write_safetensors_f32(Path(td) / "model.safetensors", params)
        dec = Decoder.from_dir(td)
        print("层结构:", [(k, sorted(g)) for k, g in dec._layers])

        genes = [f"G{i}" for i in range(50)]
        idx = {g: i for i, g in enumerate(genes)}
        x_base = np.abs(rng.normal(2.0, 1.0, 50)).astype(np.float32)
        items = [(1, "G1"), (-1, "G2"), (1, "G3"), (-1, "G1")]  # G1 重复，末次为 down

        out = dec.reconstruct(items, idx, x_base, task_index=7)
        print(f"覆盖检查: G1 末次符号 = -1 → delta = {float(out['delta'][idx['G1']]):.4f}")
        assert out["delta"][idx["G1"]] <= 0, "重复基因未按「后出现者覆盖」处理"
        assert out["n_genes"] == 3 and out["dropped"] == 1

        # 边界性质：y ≥ 0，且在 0 处连续
        raw = np.array([-50.0, -1.0, 0.0, 1e-9, 2.0])
        xb = np.full(5, 3.0)
        d = Decoder.bounded_shift(raw, xb)
        assert np.all(xb + d >= -1e-6), "下界被突破"
        assert abs(d[2] - EPS) <= 2 * EPS, "0 处不连续"
        assert np.all(np.diff(d) > 0), "边界函数非单调"

        zero = dec.reconstruct([], idx, x_base, task_index=7)
        assert np.array_equal(zero["y_pred"], x_base), "空列表应保持 baseline"
        print("decoder 自检通过（含 M.9 边界、覆盖语义、空列表）")
