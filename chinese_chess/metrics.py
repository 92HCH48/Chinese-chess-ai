# -*- coding: utf-8 -*-
"""
训练/验证指标与数据集切分工具(两个训练脚本共用)。

这里的口径都是"引擎真正能用"的口径:
  - 命中率只在**合法目标格**上取 argmax。网络输出有 90 个格子, 其中大量是
    引擎永远不会选的非法格; 把它们算进分母会把真实命中率报低一半以上
    (实测 22.8% vs 55.0%)。
  - 训练/验证**按对局切分**。按样本随机切分会让同一局的相邻手同时出现在两边,
    验证指标因此虚高。
"""

import numpy as np


def masked_accuracy(probs, targets, masks):
    """合法着法范围内的 top-1 命中率。"""
    p = np.where(masks > 0, probs, -1.0)
    return float((p.argmax(axis=1) == targets).mean())


def masked_topk(probs, targets, masks, k=3):
    """合法着法范围内的 top-k 命中率。"""
    p = np.where(masks > 0, probs, -np.inf)
    order = np.argsort(-p, axis=1)[:, :k]
    return float((order == targets[:, None]).any(axis=1).mean())


def split_by_game(groups, val_ratio, seed=42):
    """按对局切分, 返回 (train_idx, val_idx)。

    groups: 每个样本所属对局的编号(id 可重复, 相同 id 视为同一局)。
    """
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    games = np.unique(groups)
    if len(games) <= 1:
        idx = np.arange(len(groups))
        return idx, idx
    rng.shuffle(games)
    n_val = max(1, int(round(len(games) * val_ratio)))
    val_games = set(games[:n_val].tolist())
    is_val = np.fromiter((g in val_games for g in groups), dtype=bool,
                         count=len(groups))
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)
