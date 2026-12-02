# -*- coding: utf-8 -*-
"""复现子包：数据集抽象 + 单 setting 评估 + 聚合。

纯 numpy 部分（dataset 的 npz 路径、runner 的 stub 路径）不导入 torch，
可以在没有 GPU 的机器上跑单测。
"""
from .dataset import PerturbationDataset, load_h5ad, subset
from .runner import SettingResult, SettingSpec, build_setting, evaluate_setting, make_prompt, summarize

__all__ = [
    "PerturbationDataset", "load_h5ad", "subset",
    "SettingSpec", "SettingResult", "build_setting", "evaluate_setting", "make_prompt", "summarize",
]
