# -*- coding: utf-8 -*-
"""
棋盘 <-> 神经网络张量 编码。
张量形状 (15, 10, 9):
  plane 0..6   红方 K A B N R C P
  plane 7..13  黑方 K A B N R C P
  plane 14     走子方: 全1=轮到红, 全0=轮到黑
"""

import numpy as np

from board import Board, RED, BLACK, HEIGHT, WIDTH

_KINDS = 'KABNRCP'
RED_INDEX = {ch: i for i, ch in enumerate(_KINDS)}
BLACK_INDEX = {ch.lower(): 7 + i for i, ch in enumerate(_KINDS)}

N_PLANES = 15
INPUT_SIZE = N_PLANES * HEIGHT * WIDTH  # 1350
N_TARGETS = HEIGHT * WIDTH               # 90
_SQUARES = HEIGHT * WIDTH                # 90

# 字符 -> 平面号 的查找表(按 ASCII 码索引), 用于向量化编码
_PLANE_OF_ORD = np.full(128, -1, dtype=np.int8)
for _ch, _pi in {**RED_INDEX, **BLACK_INDEX}.items():
    _PLANE_OF_ORD[ord(_ch)] = _pi


def board_to_tensor(board, dtype=np.float32):
    """棋盘 -> (15,10,9) 张量。

    实现上把整盘拼成 90 个字符的字符串, 一次查表 + 花式索引, 取代原来 90 次
    Python 逐格赋值 —— 实测编码耗时从约 7.5 µs 降到约 2 µs。

    dtype 传 np.uint8 可用来存训练集: 各平面本来就是 0/1, float32 白占 4 倍
    内存(5.2 万个样本 283 MB vs 71 MB)。
    """
    t = np.zeros((N_PLANES, HEIGHT, WIDTH), dtype=dtype)
    # board.grid 恒为 HEIGHT 行 × WIDTH 列 的 ASCII 字符(棋子字母与 '.')
    ords = np.frombuffer(
        ''.join(''.join(row) for row in board.grid).encode('ascii'),
        dtype=np.uint8)
    planes = _PLANE_OF_ORD[ords]
    idx = np.flatnonzero(planes >= 0)
    t.reshape(N_PLANES, _SQUARES)[planes[idx], idx] = 1
    if board.side == RED:
        t[14].fill(1)
    return t


def flatten_tensor(t):
    return t.reshape(-1)


def move_target_index(move):
    """策略标签: 目标交叉点序号 r*9+c。"""
    return move.tr * WIDTH + move.tc


def index_to_rc(idx):
    return idx // WIDTH, idx % WIDTH


def mirror_policy_index(idx):
    """目标格序号左右镜像: (r, c) -> (r, WIDTH-1-c)。支持标量或数组。"""
    idx = np.asarray(idx)
    out = (idx // WIDTH) * WIDTH + (WIDTH - 1 - idx % WIDTH)
    return int(out) if out.ndim == 0 else out


def mirror_batch(X, y):
    """左右镜像增广: c -> WIDTH-1-c。

    这是棋规与编码的**精确对称**(双方各自的左右手方向同步翻转), 所以镜像后的
    局面照样合法、镜像后的着法照样合法, 标签只需把目标格序号一起镜像即可。
    白捡一倍数据。
    """
    Xm = np.ascontiguousarray(X[:, :, :, ::-1])
    ym = (y // WIDTH) * WIDTH + (WIDTH - 1 - y % WIDTH)
    return Xm, ym


def legal_mask_from_moves(moves):
    """一组走法 -> (90,) 的 0/1 掩码(按目标格)。

    用于两件事: (1) 只统计合法着法的命中率(引擎真正能用的口径);
    (2) 把策略的概率质量限制在候选着法上, 不让网络把容量浪费在走不到的格子上。
    """
    mask = np.zeros(N_TARGETS, dtype=np.uint8)
    for m in moves:
        mask[m.tr * WIDTH + m.tc] = 1
    return mask
