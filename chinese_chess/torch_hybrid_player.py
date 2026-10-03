# -*- coding: utf-8 -*-
"""
PyTorch 混合智能棋手: GPU 网络 + Alpha-Beta 搜索
网络负责走法排序和局面评估，搜索负责算深度
"""

import time
import torch
import numpy as np
from board import Board, Move, RED, BLACK
from encode import board_to_tensor, move_target_index
from evaluate import evaluate as heuristic_eval, PIECE_VALUE

MATE = 30000
MATE_THRESHOLD = 29000


class TorchHybridPlayer:
    """GPU 网络 + Alpha-Beta 混合搜索"""

    def __init__(self, weight_path, net_type='fc', device=None,
                 time_ms=3000, max_depth=6):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.time_ms = time_ms
        self.max_depth = max_depth

        if net_type == 'conv':
            from torch_conv_network import TorchConvPolicyValueNet
            self.net = TorchConvPolicyValueNet().to(device)
        else:
            from torch_network import TorchPolicyValueNet
            self.net = TorchPolicyValueNet().to(device)

        self.net.load(weight_path)
        self.net.eval()
        print(f"[TorchHybrid] {weight_path} -> {device} | "
              f"time={time_ms}ms depth={max_depth}")

    def _policy_scores(self, board):
        """用网络获取局面的策略分布和价值"""
        tensor = board_to_tensor(board)
        self.net.eval()
        with torch.no_grad():
            policy, value = self.net.predict(tensor)
        return policy, float(value)

    def _eval(self, board, net_value=None):
        """融合网络价值和启发式评估"""
        if net_value is not None:
            # 网络价值占 60%，启发式占 40%
            heur = heuristic_eval(board) * board.side
            # 归一化启发式到 [-1, 1]
            heur_norm = np.tanh(heur / 1000.0)
            return 0.6 * net_value + 0.4 * heur_norm
        return heuristic_eval(board) * board.side

    def _order_moves(self, board, moves, policy):
        """用网络策略排序走法"""
        def key(m):
            idx = move_target_index(m)
            p = float(policy[idx]) if 0 <= idx < len(policy) else 0
            s = p * 1_000_000
            # 吃子加分
            if m.captured != '.':
                s += 100_000 + PIECE_VALUE[m.captured.upper()] * 1000
            return s
        moves.sort(key=key, reverse=True)
        return moves

    def choose_move(self, board):
        legal = board.gen_legal_moves()
        if not legal:
            return None
        if len(legal) == 1:
            return legal[0]

        self.start_time = time.perf_counter()
        self.nodes = 0
        self.stop = False

        best_move = legal[0]

        # 迭代加深
        for depth in range(1, self.max_depth + 1):
            score, move = self._root_search(board, depth)
            if self.stop:
                break
            if move is not None:
                best_move = move
            elapsed = (time.perf_counter() - self.start_time) * 1000
            if elapsed > self.time_ms * 0.8:
                break

        return best_move

    def _root_search(self, board, depth):
        policy, _ = self._policy_scores(board)
        moves = self._order_moves(board, board.gen_legal_moves(), policy)

        best_score = -MATE
        best_move = moves[0] if moves else None
        alpha = -MATE

        for m in moves:
            board.make_move(m)
            score = -self._negamax(board, depth - 1, -MATE, -alpha,
                                   -(alpha + 1), 1)
            board.undo_move()

            if self.stop:
                break

            if score > best_score:
                best_score = score
                best_move = m
            if score > alpha:
                alpha = score

        return best_score, best_move

    def _negamax(self, board, depth, alpha, beta, fail_hi, ply):
        self.nodes += 1
        if (self.nodes & 4095) == 0:
            if time.perf_counter() - self.start_time > self.time_ms / 1000:
                self.stop = True
                return 0

        if self.stop:
            return 0

        legal = board.gen_legal_moves()
        if not legal:
            return -MATE + ply  # 被困毙

        if depth <= 0:
            # 用网络评估
            policy, net_value = self._policy_scores(board)
            return self._eval(board, net_value)

        # 网络排序
        policy, net_value = self._policy_scores(board)
        moves = self._order_moves(board, legal, policy)

        best_score = -MATE
        for m in moves:
            board.make_move(m)
            score = -self._negamax(board, depth - 1, -beta, -alpha,
                                   -(alpha + 1), ply + 1)
            board.undo_move()

            if self.stop:
                return 0

            if score > best_score:
                best_score = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        return best_score

    def search_stats(self):
        return {'nodes': self.nodes}
