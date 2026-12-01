# -*- coding: utf-8 -*-
"""
统一对弈决策器: 封装三种 AI 模式
  search : 纯 Alpha-Beta 搜索
  net    : 纯神经网络决策
  hybrid : 网络引导搜索 (策略概率排序 + 可选网络价值叶评估)
"""

import numpy as np

from board import Board, RED, BLACK
from encode import board_to_tensor, flatten_tensor, index_to_rc
from network import PolicyValueNet
from conv_network import ConvPolicyValueNet
from ai import ChessAI
from evaluate import evaluate, PIECE_VALUE

# 价值头输出是 tanh(score / VALUE_SCALE), 这里按同一尺度换算回分值
VALUE_SCALE = 600.0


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
    """纯神经网络玩家: 只在合法着法里取策略概率最大的一个。"""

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

    在 ChessAI 的全套强搜索之上:
      - 走法排序时给"安静走法"叠加策略网络优先级;
      - 可选: 叶节点用网络价值头(需 value_blend > 0)。

    两个关键的成本控制(实测必需, 否则网络是净亏):
      - net_ply_limit: 只在搜索树前 N 层调用网络。实测一次推理约 33 µs,
        等于一个搜索节点的 69%; 不限制层数时, 同样深度下墙钟反而慢 16%。
      - policy_cache: 同一局面在一次搜索里会被反复排序, 按 zobrist 缓存后
        重复局面只推理一次。
    """

    def __init__(self, weights_path, level='normal', max_depth=5,
                 time_ms=4000, blend=0.0, policy_weight=400.0,
                 net_ply_limit=3, policy_cache=True, value_blend=0.0):
        # 必须先建好缓存: super().__init__ 会调用 _reset_search_tables()
        self._pcache = {}
        super().__init__(level)
        self.max_depth = max_depth
        self.time_ms = time_ms
        self.policy_weight = policy_weight
        self.net_ply_limit = net_ply_limit
        self.policy_cache = policy_cache
        self.value_blend = float(value_blend)
        self.net = load_net(weights_path)

    # ---------- 缓存生命周期 ----------
    def _reset_search_tables(self):
        super()._reset_search_tables()
        # choose_move 每次都会经过这里, 顺便清掉跨步的策略缓存, 避免无限增长
        cache = getattr(self, '_pcache', None)
        if cache is not None:
            cache.clear()

    def _net_outputs(self, board):
        """(policy(90,), value(float)), 按局面哈希缓存。"""
        key = board.zobrist
        hit = self._pcache.get(key)
        if hit is None:
            x = flatten_tensor(board_to_tensor(board))
            probs, value = self.net.predict(x)
            hit = (np.asarray(probs, dtype=np.float64).reshape(-1),
                   float(np.asarray(value).reshape(-1)[0]))
            if self.policy_cache:
                self._pcache[key] = hit
        return hit

    def _get_policy(self, board):
        return self._net_outputs(board)[0]

    # ---------- 叶评估: 可选融合网络价值 ----------
    def leaf_eval(self, board):
        """value_blend=0 用手工评估(默认);
        =1 完全用网络价值(此时连 evaluate() 都不用调, 单叶成本更低);
        0<v<1 两者加权(需要同时算, 会更贵)。"""
        if self.value_blend <= 0.0:
            return evaluate(board) * board.side
        try:
            v = self._net_outputs(board)[1]
        except Exception:
            return evaluate(board) * board.side
        if self.value_blend >= 1.0:
            return v * VALUE_SCALE
        heur = evaluate(board) * board.side
        return (1.0 - self.value_blend) * heur + \
            self.value_blend * v * VALUE_SCALE

    # ---------- 走法排序 ----------
    def order_moves(self, board, moves, tt_move, ply=0):
        # 深层节点: 直接用父类的纯 CPU 排序, 省掉网络推理。
        # 残局(盘面已简化)同样不用网络 —— 它是用大师棋谱训的, 残局里没有
        # "该怎么赢"的概念, 而它的排序分会改变 LMR 裁掉哪些着法, 反而有害
        # (实测车兵 vs 士象全: 用网络 100 手收不了尾, 关掉 24 手取胜)。
        if ply > self.net_ply_limit or not getattr(self, '_net_ok', True):
            return super().order_moves(board, moves, tt_move, ply)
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
                        blend=config.get('blend', 0.35),
                        policy_weight=config.get('policy_weight', 400.0),
                        net_ply_limit=config.get('net_ply_limit', 3),
                        policy_cache=config.get('policy_cache', True),
                        value_blend=config.get('value_blend', 0.0))
    raise ValueError(mode)
