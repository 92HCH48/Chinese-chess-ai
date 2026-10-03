# -*- coding: utf-8 -*-
"""
统一对弈决策器: 封装三种 AI 模式
  search : 纯 Alpha-Beta 搜索
  net    : 纯神经网络决策
  hybrid : 网络引导搜索 (策略概率排序 + 网络价值评估叶节点)
"""

import numpy as np

from board import Board, RED, BLACK
from encode import board_to_tensor, flatten_tensor, index_to_rc
from network import PolicyValueNet
from conv_network import ConvPolicyValueNet
from ai import ChessAI
from evaluate import PIECE_VALUE


def load_net(weights_path):
    """根据权重内容自动选择 FC 或卷积网络。"""
    data = np.load(weights_path)
    if 'Wc' in data.files:
        net = ConvPolicyValueNet()
    else:
        net = PolicyValueNet()
    net.load(weights_path)
    return net


class NetPlayer:
    """纯神经网络玩家。"""

    def __init__(self, weights_path):
        self.net = load_net(weights_path)

    def choose_move(self, board):
        legal = board.gen_legal_moves()
        if not legal:
            return None
        x = flatten_tensor(board_to_tensor(board))
        probs, value = self.net.predict(x)

        best = None
        best_p = -1.0
        for m in legal:
            idx = m.tr * 9 + m.tc
            p = float(probs[idx])
            if p > best_p:
                best_p = p
                best = m
        return best

    def eval_value(self, board):
        x = flatten_tensor(board_to_tensor(board))
        _, value = self.net.predict(x)
        return value

class HybridAI(ChessAI):
    """棋谱增强的搜索引擎。

    直接继承 ChessAI 的全套强搜索(深 Alpha-Beta、置换表、空着裁剪、
    静态搜索), 仅在走法排序时给安静走法叠加棋谱策略网络的优先级。
    不使用网络价值头(棋谱训练未训练价值), 叶节点仍走手工评估。
    """

    def __init__(self, weights_path, level='normal', max_depth=5,
                 time_ms=4000, blend=0.0, policy_weight=400.0):
        super().__init__(level)
        self.max_depth = max_depth
        self.time_ms = time_ms
        self.policy_weight = policy_weight
        self.net = load_net(weights_path)

    def set_level(self, level):
        super().set_level(level)

    def _get_policy(self, board):
        x = flatten_tensor(board_to_tensor(board))
        probs, _ = self.net.predict(x)
        return probs

    def order_moves(self, board, moves, tt_move, ply=0):
        try:
            policy = self._get_policy(board)
        except Exception:
            policy = None
        killer_slots = self.killers.get(ply, [])

        def key(m):
            s = 0
            if self._same_move(m, tt_move):
                s += 10_000_000
            if m.captured != '.':
                victim = PIECE_VALUE[m.captured.upper()]
                attacker = PIECE_VALUE[board.grid[m.fr][m.fc].upper()]
                s += 1_000_000 + victim * 10 - attacker
            else:
                if self._same_move(
                        m, killer_slots[0] if len(killer_slots) > 0 else None):
                    s += 900_000
                elif self._same_move(
                        m, killer_slots[1] if len(killer_slots) > 1 else None):
                    s += 800_000
                s += self.history.get((m.fr, m.fc, m.tr, m.tc), 0)
                if policy is not None:
                    s += self.policy_weight * float(policy[m.tr * 9 + m.tc])
            return s

        moves.sort(key=key, reverse=True)
        return moves


def make_player(config, level='normal', weights_path='model/weights.npz'):
    """config 可以是字符串模式名, 或带参数的字典。"""
    if isinstance(config, str):
        config = {'mode': config}
    mode = config.get('mode', 'search')
    level = config.get('level', level)
    weights_path = config.get('weights_path', weights_path)
    if mode == 'search':
        ai = ChessAI(level)
        if 'time_ms' in config:
            ai.time_ms = config['time_ms']
        return ai
    if mode == 'net':
        return NetPlayer(weights_path)
    if mode == 'hybrid':
        return HybridAI(weights_path, level,
                        max_depth=config.get('max_depth', 3),
                        time_ms=config.get('time_ms', 200),
                        blend=config.get('blend', 0.35))
    raise ValueError(mode)
