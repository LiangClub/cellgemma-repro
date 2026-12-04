#!/usr/bin/env python3
"""Generic dataset adapter: any expression source + a manifest -> PerturbationDataset.

Supported sources
-----------------
h5ad      : anndata (dense or sparse X, optional layer)
mtx       : 10x style directory with matrix.mtx(.gz) + features.tsv + barcodes.tsv
csv       : genes x cells or cells x genes dense csv
npz       : our own {X, genes, labels, ...} cache

Manifest (JSON or YAML), see datasets/_template.json:

    {
      "name": "lusc_io",
      "source":  {"type": "h5ad", "path": "...", "layer": null},
      "obs":     {"condition": "perturbation", "control": "control",
                  "donor": "patient_id", "timepoint": "timepoint", "pre": "pre",
                  "cell_type": "cell_type", "label": "response"},
      "mode":    "condition",          // "condition" | "paired"
      "genes":   {"uppercase": true, "min_cells": 3},
      "normalize": "auto",             // "auto" | "log1p" | "raw"
      "max_cells_per_group": 400,
      "seed": 0
    }

`mode = paired` turns pre/post samples of the same donor into one "condition"
whose x_base is the donor's pre-treatment mean and whose delta is
post - pre. That is the shape the custom decoder needs.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.io import mmread

from .dataset import PerturbationDataset, _maybe_log1p


def _normalize(X: np.ndarray, mode: str) -> np.ndarray:
    if mode == "raw":
        return X
    if mode == "log1p":
        depth = np.asarray(X.sum(axis=1, keepdims=True), dtype=np.float32)
        depth[depth == 0] = 1.0
        return np.log1p(X / depth * 1e4).astype(np.float32)
    return _maybe_log1p(X, {}).astype(np.float32)


# --------------------------------------------------------------------------- spec


@dataclass
class DatasetSpec:
    name: str
    source: dict
    obs: dict = field(default_factory=dict)
    mode: str = "condition"
    genes: dict = field(default_factory=dict)
    normalize: str = "auto"
    max_cells_per_group: int = 400
    max_control_cells: int = 2000
    min_cells: int = 3
    seed: int = 0


def load_spec(path: str | os.PathLike) -> DatasetSpec:
    text = Path(path).read_text(encoding="utf-8")
    if path.endswith((".yaml", ".yml")):
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ValueError("需要 pyyaml 才能读 yaml，或改用 .json") from exc
        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    return DatasetSpec(
        name=raw["name"],
        source=raw["source"],
        obs=raw.get("obs", {}),
        mode=raw.get("mode", "condition"),
        genes=raw.get("genes", {}),
        normalize=raw.get("normalize", "auto"),
        max_cells_per_group=int(raw.get("max_cells_per_group", 400)),
        max_control_cells=int(raw.get("max_control_cells", 2000)),
        min_cells=int(raw.get("min_cells", 3)),
        seed=int(raw.get("seed", 0)),
    )


# ------------------------------------------------------------------------- loaders


def _to_dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if sp.issparse(x) else x, dtype=np.float32)


def load_h5ad(path: str, layer: str | None = None) -> tuple[np.ndarray, list[str], dict]:
    import anndata as ad

    adata = ad.read_h5ad(path)
    x = adata.layers[layer] if layer else adata.X
    obs = {k: np.asarray(adata.obs[k].astype(str)) for k in adata.obs.columns}
    if obs:
        n = min(len(v) for v in obs.values())
        obs = {k: v[:n] for k, v in obs.items()}
    return _to_dense(x), [str(g) for g in adata.var_names], obs


def load_csv(path: str, orientation: str = "genes_x_cells") -> tuple[np.ndarray, list[str], dict]:
    import pandas as pd

    df = pd.read_csv(path, index_col=0)
    if orientation == "cells_x_genes":
        return df.to_numpy(dtype=np.float32), [str(i) for i in df.columns], {}
    return df.to_numpy(dtype=np.float32).T, [str(i) for i in df.index], {}


def load_mtx(dirpath: str) -> tuple[np.ndarray, list[str], dict]:
    import gzip
    import pandas as pd

    d = Path(dirpath)
    mat = next(p for p in d.iterdir() if p.name.startswith("matrix.mtx"))
    opener = gzip.open if str(mat).endswith(".gz") else open
    with opener(mat, "rb") as fh:
        X = mmread(fh).tocsr()
    feat = next(p for p in d.iterdir() if p.name.startswith("features") or p.name.startswith("genes"))
    genes = _read_first_column(feat)
    return X.T.toarray().astype(np.float32), genes, {}


def _read_first_column(path: Path) -> list[str]:
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    out = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            out.append(line.split("\t")[0].strip())
    return out


def load_npz(path: str) -> tuple[np.ndarray, list[str], dict]:
    z = np.load(path, allow_pickle=True)
    x = z["X"]
    x = x.toarray() if sp.issparse(x) else np.asarray(x, dtype=np.float32)
    genes = [str(g) for g in z["genes"]]
    obs = {k: z[k] for k in z.files if k not in ("X", "genes")}
    return x.astype(np.float32), genes, obs


LOADERS = {"h5ad": load_h5ad, "csv": load_csv, "mtx": load_mtx, "npz": load_npz}


def load_source(src: dict) -> tuple[np.ndarray, list[str], dict]:
    kind = src["type"]
    if kind not in LOADERS:
        raise ValueError(f"不支持的 source.type={kind!r}，可选 {sorted(LOADERS)}")
    if kind == "h5ad":
        X, genes, obs = load_h5ad(src["path"], src.get("layer"))
    elif kind == "csv":
        X, genes, obs = load_csv(src["path"], src.get("orientation", "genes_x_cells"))
    else:
        X, genes, obs = LOADERS[kind](src["path"])
    sidecar = src.get("labels")
    if sidecar:
        import pandas as pd
        sep = "," if str(sidecar).lower().endswith(".csv") else "\t"
        df = pd.read_csv(sidecar, sep=sep)
        for col in df.columns:
            obs[col] = np.asarray(df[col].astype(str))
    return X, genes, obs


# ------------------------------------------------------------------------ builders


def _pick(obs: dict, key: str | None, n: int, default: str) -> np.ndarray:
    if key and key in obs:
        return obs[key]
    return np.full(n, default, dtype=object)


def build_condition_dataset(spec: DatasetSpec) -> tuple[PerturbationDataset, dict]:
    X, genes, obs = load_source(spec.source)
    n = X.shape[0]
    cond_key = spec.obs.get("condition")
    if not cond_key or cond_key not in obs:
        raise ValueError(f"obs.condition={cond_key!r} 不在数据里，现有列：{sorted(obs)[:20]}")
    cond = np.asarray(obs[cond_key]).astype(str)
    control = spec.obs.get("control", "control")

    if spec.genes.get("uppercase", True):
        genes = [g.upper() for g in genes]

    X = _normalize(X, spec.normalize)

    # drop genes seen in too few cells
    min_cells = int(spec.genes.get("min_cells", spec.min_cells))
    keep = np.asarray((X > 0).sum(axis=0)).ravel() >= min_cells
    X = X[:, keep]
    genes = [g for g, k in zip(genes, keep) if k]

    rng = np.random.default_rng(spec.seed)
    labels = []
    idx_all = []
    qc = {"n_cells_input": int(n), "n_genes": len(genes), "dropped_conditions": []}
    groups: dict[str, np.ndarray] = {}
    for label in np.unique(cond):
        idx = np.flatnonzero(cond == label)
        cap = spec.max_control_cells if label == control else spec.max_cells_per_group
        if idx.size < spec.min_cells:
            qc["dropped_conditions"].append(label)
            continue
        if idx.size > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        groups[label] = np.sort(idx)

    for label, idx in groups.items():
        labels.extend([label] * idx.size)
        idx_all.append(idx)

    if not idx_all:
        raise ValueError("没有满足 min_cells 的条件")
    idx_all_arr = np.concatenate(idx_all)
    labels = np.asarray(labels)
    qc["n_cells_kept"] = int(idx_all_arr.size)
    qc["n_conditions"] = int(len(groups))
    qc["n_control"] = int((labels == control).sum())
    sizes = [groups[k].size for k in groups]
    qc["cells_per_condition_median"] = float(np.median(sizes))

    # per-cell covariates stay out of meta (meta is json-serialised); keep counts only
    for key in ("donor", "timepoint", "cell_type", "label"):
        col = spec.obs.get(key)
        if col and col in obs:
            qc[f"n_{key}"] = int(len(np.unique(np.asarray(obs[col]))))
    ds = PerturbationDataset(
        name=spec.name, X=X[idx_all_arr], genes=genes, labels=labels,
        control_label=control, meta={"spec": spec.__dict__, "qc": qc},
    )
    return ds, qc


def build_paired_dataset(spec: DatasetSpec) -> tuple[PerturbationDataset, dict, list[dict]]:
    """Pre/post design: each donor becomes one condition `donor||post-vs-pre`.

    Returns the cell-level dataset grouped by (donor, timepoint) plus, for
    every donor with both time points, a record with x_base (pre mean) and
    delta (post - pre).
    """
    X, genes, obs = load_source(spec.source)
    n = X.shape[0]
    donor_key = spec.obs.get("donor")
    time_key = spec.obs.get("timepoint")
    pre = spec.obs.get("pre", "pre")
    if not donor_key or donor_key not in obs:
        raise ValueError(f"paired 模式需要 obs.donor（当前 {donor_key!r}）")
    if not time_key or time_key not in obs:
        raise ValueError(f"paired 模式需要 obs.timepoint（当前 {time_key!r}）")

    donors = np.asarray(obs[donor_key]).astype(str)
    times = np.asarray(obs[time_key]).astype(str)
    labels = np.char.add(np.char.add(donors, "||"), times)

    if spec.genes.get("uppercase", True):
        genes = [g.upper() for g in genes]
    X = _normalize(X, spec.normalize)
    keep = np.asarray((X > 0).sum(axis=0)).ravel() >= int(spec.genes.get("min_cells", spec.min_cells))
    X = X[:, keep]
    genes = [g for g, k in zip(genes, keep) if k]

    rng = np.random.default_rng(spec.seed)
    idx_all, lab_all = [], []
    per_group_means: dict[str, np.ndarray] = {}
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        if idx.size < spec.min_cells:
            continue
        if idx.size > spec.max_cells_per_group:
            idx = rng.choice(idx, size=spec.max_cells_per_group, replace=False)
        idx_all.append(idx)
        lab_all.extend([label] * idx.size)
        per_group_means[label] = np.asarray(X[idx].mean(axis=0)).ravel()

    idx_all_arr = np.concatenate(idx_all)
    lab_all = np.asarray(lab_all)
    ds = PerturbationDataset(
        name=spec.name, X=X[idx_all_arr], genes=genes, labels=lab_all,
        control_label="__none__", meta={"spec": spec.__dict__, "qc": {}},
    )

    pairs = []
    for donor in np.unique(donors):
        a, b = f"{donor}||{pre}", None
        post_labels = [l for l in per_group_means if l.startswith(f"{donor}||") and not l.endswith(f"||{pre}")]
        if a not in per_group_means or not post_labels:
            continue
        for pl in post_labels:
            pairs.append({
                "donor": donor,
                "x_base": per_group_means[a].astype(np.float32),
                "delta": (per_group_means[pl] - per_group_means[a]).astype(np.float32),
                "post_label": pl,
            })
    qc = {"n_cells_kept": int(idx_all_arr.size), "n_donors_with_pairs": len({p["donor"] for p in pairs}),
          "n_pairs": len(pairs), "n_genes": len(genes)}
    ds.meta["qc"] = qc
    return ds, qc, pairs


def build(spec_path: str) -> tuple[PerturbationDataset, dict, list[dict]]:
    spec = load_spec(spec_path)
    if spec.mode == "paired":
        ds, qc, pairs = build_paired_dataset(spec)
        return ds, qc, pairs
    ds, qc = build_condition_dataset(spec)
    return ds, qc, []







