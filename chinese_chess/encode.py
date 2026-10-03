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


def board_to_tensor(board):
    t = np.zeros((N_PLANES, HEIGHT, WIDTH), dtype=np.float32)
    for r in range(HEIGHT):
        for c in range(WIDTH):
            p = board.grid[r][c]
            if p == '.':
                continue
            if p.isupper():
                t[RED_INDEX[p]][r][c] = 1.0
            else:
                t[BLACK_INDEX[p]][r][c] = 1.0
    if board.side == RED:
        t[14].fill(1.0)
    return t


def flatten_tensor(t):
    return t.reshape(-1)


def move_target_index(move):
    """策略标签: 目标交叉点序号 r*9+c。"""
    return move.tr * WIDTH + move.tc


def index_to_rc(idx):
    return idx // WIDTH, idx % WIDTH
