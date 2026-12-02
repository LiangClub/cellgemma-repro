# -*- coding: utf-8 -*-
"""复现用的数据集抽象：把 h5ad / npz 统一成「细胞 × 基因 + 扰动标签」。

设计原则：
- 不依赖 scanpy；anndata 仅在真正读 .h5ad 时才导入（纯 numpy 自检不需要它）。
- 所有表达值统一到 **log1p 空间**（论文的输入空间），`load` 时按需归一化。
- 扰动标签是字符串；control 用一个固定标签（默认 "control"）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

CONTROL_LABELS = {"control", "ctrl", "wt", "wildtype", "non-targeting", "ntc", "nt", "vehicle", "dmso", "nan"}


def _norm_label(s: str) -> str:
    return str(s).strip().lower()


@dataclass
class PerturbationDataset:
    """一个数据集：表达矩阵 + 基因名 + 每个细胞的扰动标签。"""

    name: str
    X: np.ndarray                      # (n_cells, n_genes) float32，log1p 空间
    genes: list[str]                   # 大写 HGNC，与 X 列对齐
    labels: np.ndarray                 # (n_cells,) 扰动标签（原始大小写）
    control_label: str = "control"
    meta: dict = field(default_factory=dict)

    # ---------- 基本属性 ----------
    @property
    def n_cells(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.X.shape[1])

    def is_control(self) -> np.ndarray:
        return np.char.lower(np.asarray(self.labels, dtype=str)) == self.control_label.lower()

    def perturbations(self) -> list[str]:
        lab = np.asarray(self.labels, dtype=str)
        ctrl = self.is_control()
        uniq = sorted(set(lab[~ctrl].tolist()))
        return uniq

    def cells_for(self, label: str, max_cells: int | None = None, seed: int = 0) -> np.ndarray:
        idx = np.flatnonzero(np.asarray(self.labels, dtype=str) == label)
        if max_cells is not None and idx.size > max_cells:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(idx, size=max_cells, replace=False))
        return idx

    # ---------- 均值 / delta ----------
    def mean_expr(self, idx: np.ndarray) -> np.ndarray:
        if idx.size == 0:
            raise ValueError("空的细胞集合")
        return self.X[idx].mean(axis=0).astype(np.float32)

    def control_mean(self, max_cells: int | None = None, seed: int = 0) -> np.ndarray:
        ctrl_idx = np.flatnonzero(self.is_control())
        if ctrl_idx.size == 0:
            raise ValueError(f"{self.name}: 找不到 control（标签集合里没有 {self.control_label!r}）")
        if max_cells is not None and ctrl_idx.size > max_cells:
            rng = np.random.default_rng(seed)
            ctrl_idx = np.sort(rng.choice(ctrl_idx, size=max_cells, replace=False))
        return self.mean_expr(ctrl_idx)

    def perturbed_mean(self, label: str, max_cells: int | None = None, seed: int = 0) -> np.ndarray:
        idx = self.cells_for(label, max_cells=max_cells, seed=seed)
        if idx.size == 0:
            raise KeyError(f"{self.name}: 没有扰动 {label!r}")
        return self.mean_expr(idx)

    def true_delta(self, label: str, max_cells: int | None = None, seed: int = 0) -> np.ndarray:
        return self.perturbed_mean(label, max_cells, seed) - self.control_mean(max_cells, seed)

    # ---------- 复孔上界 ----------
    def replicate_upper(self, label: str, metric, seed: int = 0, n_split: int = 1,
                        ctrl_mean: np.ndarray | None = None) -> float:
        """把该扰动的细胞随机劈两半，各自求「相对 control」的 delta，再算两者一致性。

        注意：两半都必须减去 **control 均值**，而不是这两半的合并均值 ——
        用合并均值会让两个 delta 恰好互为相反数，相关系数恒为 −1。
        """
        idx = self.cells_for(label, seed=seed)
        if idx.size < 4:
            return float("nan")
        if ctrl_mean is None:
            ctrl_mean = self.control_mean()
        vals = []
        for rep in range(max(1, n_split)):
            rng = np.random.default_rng(seed + rep)
            perm = rng.permutation(idx)
            half = perm.size // 2
            a, b = perm[:half], perm[half:]
            da = self.X[a].mean(axis=0) - ctrl_mean
            db = self.X[b].mean(axis=0) - ctrl_mean
            a_std, b_std = float(np.std(da)), float(np.std(db))
            if a_std < 1e-12 or b_std < 1e-12:
                vals.append(0.0)
                continue
            vals.append(float(metric(da.astype(np.float32), db.astype(np.float32))))
        return float(np.nanmean(vals))

    # ---------- 序列化 ----------
    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            X=self.X.astype(np.float32),
            genes=np.array([str(g) for g in self.genes], dtype=object),
            labels=np.array([str(x) for x in self.labels], dtype=object),
            control_label=np.array([str(self.control_label)], dtype=object),
            meta_json=np.array([json.dumps(self.meta, ensure_ascii=False)], dtype=object),
            name=np.array([str(self.name)], dtype=object),
        )

    @classmethod
    def load_npz(cls, path: str) -> "PerturbationDataset":
        with np.load(path, allow_pickle=True) as z:
            meta = {}
            if "meta_json" in z:
                try:
                    meta = json.loads(str(z["meta_json"][0]))
                except Exception:
                    meta = {}
            return cls(
                name=str(z["name"][0]) if "name" in z else path,
                X=np.asarray(z["X"], dtype=np.float32),
                genes=[str(g) for g in z["genes"]],
                labels=np.asarray(z["labels"]).astype(str),
                control_label=str(z["control_label"][0]) if "control_label" in z else "control",
                meta=meta,
            )


# ---------------------------------------------------------------- 读 h5ad

def _maybe_log1p(X: np.ndarray, meta: dict) -> np.ndarray:
    """判断是否需要 log1p：整数计数且最大值很大 → 先库大小归一化再 log1p。"""
    sample = X[: min(2000, X.shape[0])]
    vmax = float(np.nanmax(sample)) if sample.size else 0.0
    frac_int = float(np.mean(np.isclose(sample, np.round(sample)))) if sample.size else 0.0
    meta["raw_max"] = vmax
    meta["raw_integer_fraction"] = frac_int
    if vmax > 30.0 and frac_int > 0.9:
        depth = np.asarray(X.sum(axis=1, keepdims=True), dtype=np.float32)
        target = float(np.median(depth))
        X = X * (target / np.maximum(depth, 1.0))
        X = np.log1p(X)
        meta["normalized"] = "library_size+log1p"
    else:
        meta["normalized"] = "assumed_log1p"
    return X.astype(np.float32)


def load_h5ad(
    path: str,
    perturbation_key: str = "perturbation",
    control_label: str = "control",
    cell_line_key: str | None = "cell_line",
    layer: str | None = None,
    max_cells: int | None = None,
    seed: int = 0,
    uppercase_genes: bool = True,
) -> PerturbationDataset:
    import anndata as ad  # 延迟导入

    adata = ad.read_h5ad(path)
    if max_cells is not None and adata.n_obs > max_cells:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(adata.n_obs, size=max_cells, replace=False))
        adata = adata[keep].copy()

    X = adata.layers[layer] if layer else adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)

    genes = [str(g) for g in adata.var_names]
    if uppercase_genes:
        genes = [g.upper() for g in genes]

    if perturbation_key not in adata.obs:
        raise KeyError(f"{path}: obs 里没有 {perturbation_key!r}，实际有 {list(adata.obs.columns)[:20]}")
    labels = np.asarray(adata.obs[perturbation_key].astype(str))

    meta: dict = {"path": str(path), "n_obs": int(adata.n_obs), "n_vars": int(adata.n_vars),
                  "perturbation_key": perturbation_key, "layer": layer}
    if cell_line_key and cell_line_key in adata.obs:
        meta["cell_lines"] = sorted(set(np.asarray(adata.obs[cell_line_key].astype(str)).tolist()))[:10]

    X = _maybe_log1p(X, meta)
    return PerturbationDataset(name=str(path), X=X, genes=genes, labels=labels,
                               control_label=control_label, meta=meta)


def subset(ds: PerturbationDataset, labels: Sequence[str], per_label: int = 10,
           n_control: int = 200, seed: int = 0) -> "PerturbationDataset":
    """抽一个可在本地跑的小子集：全部 control + 指定扰动各 per_label 个细胞。"""
    rng = np.random.default_rng(seed)
    keep: list[int] = []
    ctrl = np.flatnonzero(ds.is_control())
    if ctrl.size:
        keep.extend(rng.choice(ctrl, size=min(n_control, ctrl.size), replace=False).tolist())
    for lab in labels:
        idx = np.flatnonzero(np.asarray(ds.labels, dtype=str) == lab)
        if idx.size:
            keep.extend(rng.choice(idx, size=min(per_label, idx.size), replace=False).tolist())
    keep = sorted(set(keep))
    return PerturbationDataset(
        name=ds.name + "#subset",
        X=ds.X[keep],
        genes=list(ds.genes),
        labels=ds.labels[keep],
        control_label=ds.control_label,
        meta={**ds.meta, "subset_of": ds.name, "subset_labels": list(labels)},
    )

def read_obs_labels_h5(path: str, key: str = "perturbation") -> np.ndarray:
    """只读 obs 里的一列（不碰 X）。兼容 AnnData 的 categorical（codes+categories）。"""
    import h5py

    with h5py.File(path, "r") as f:
        if "obs" not in f or key not in f["obs"]:
            raise KeyError(f"{path}: obs 里没有 {key!r}，实际有 {list(f['obs'].keys())[:20]}")
        node = f["obs"][key]
        if isinstance(node, h5py.Group):
            codes = node["codes"][:]
            cats = [x.decode() if isinstance(x, bytes) else str(x) for x in node["categories"][:]]
            return np.asarray([cats[i] for i in codes], dtype=object).astype(str)
        vals = node[:]
        return np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in vals], dtype=object).astype(str)


def load_h5ad_rows(
    path: str,
    keep: np.ndarray,
    perturbation_key: str = "perturbation",
    control_label: str = "control",
    cell_line_key: str | None = "cell_line",
    uppercase_genes: bool = True,
    chunk: int = 20000,
    verbose: bool = True,
) -> PerturbationDataset:
    """按行号只读需要的那几百个细胞，避免把 30 万 × 3.3 万稠密矩阵整个读进内存。

    要求 X 是 h5py.Dataset（稠密存储）；若 X 是 CSR 组，退回 load_h5ad 全量读。
    """
    import h5py

    keep = np.sort(np.asarray(keep, dtype=np.int64))
    with h5py.File(path, "r") as f:
        if "var" in f:
            vnode = f["var"]
            if isinstance(vnode, h5py.Group) and "gene_name" in vnode:
                genes = [x.decode() if isinstance(x, bytes) else str(x) for x in vnode["gene_name"][:]]
            else:
                genes = [x.decode() if isinstance(x, bytes) else str(x) for x in vnode["_index"][:]]
        else:
            genes = [f"g{i}" for i in range(int(f["X"].shape[1]))]
        if uppercase_genes:
            genes = [g.upper() for g in genes]
        xnode = f["X"]
        if not isinstance(xnode, h5py.Dataset):
            if verbose:
                print("[rows] X 不是稠密 Dataset，退回 load_h5ad 全量读", flush=True)
            return load_h5ad(path, perturbation_key=perturbation_key, control_label=control_label,
                             cell_line_key=cell_line_key, uppercase_genes=uppercase_genes)
        n_genes = int(xnode.shape[1])
        out = np.empty((keep.size, n_genes), dtype=np.float32)
        for lo in range(0, keep.size, chunk):
            hi = min(lo + chunk, keep.size)
            if verbose:
                print(f"[rows] {hi}/{keep.size}", flush=True)
            out[lo:hi] = np.asarray(xnode[keep[lo:hi]], dtype=np.float32)

    labels = read_obs_labels_h5(path, perturbation_key)[keep]
    meta: dict = {"path": str(path), "n_obs": int(keep.size), "n_vars": n_genes,
                  "perturbation_key": perturbation_key, "read_mode": "rows"}
    X = _maybe_log1p(out, meta)
    return PerturbationDataset(name=str(path), X=X, genes=genes, labels=labels,
                               control_label=control_label, meta=meta)
