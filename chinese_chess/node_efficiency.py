# -*- coding: utf-8 -*-
"""
节点效率诊断:
对同一批局面、同一固定深度, 比较两种走法排序下 Alpha-Beta 访问的节点数:
  A) 原引擎的手工/杀手/历史排序
  B) 网络策略概率排序
节点越少说明排序越能触发剪枝。这是"网络直觉辅助搜索"的直接量化证据。
"""

import numpy as np

from board import Board, Move
from ai import ChessAI, INF, MATE
from encode import board_to_tensor
from network import PolicyValueNet


def fixed_depth_search(ai, board, depth, order_fn=None):
    """以指定排序跑固定深度的根搜索, 返回访问节点数与最优分。"""
    ai.nodes = 0
    ai.tt = {}
    root_moves = board.gen_legal_moves()
    ordered = order_fn(board, root_moves) if order_fn else ai.order_moves(
        board, root_moves, None, 0)

    def negamax(b, d, alpha, beta, ply):
        ai.nodes += 1
        if d <= 0:
            return ai.quiescence(b, alpha, beta, ply)
        moves = b.gen_pseudo_moves()
        if not moves:
            return -(MATE - ply)
        moves = order_fn(b, moves) if order_fn else ai.order_moves(
            b, moves, None, ply)
        best = -INF
        legal = 0
        for m in moves:
            b.make_move(m)
            if b.in_check(b.side):
                b.undo_move()
                continue
            legal += 1
            score = -negamax(b, d - 1, -beta, -alpha, ply + 1)
            b.undo_move()
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break
        if legal == 0:
            return -(MATE - ply)
        return best

    alpha, beta = -INF, INF
    best = -INF
    for m in ordered:
        board.make_move(m)
        score = -negamax(board, depth - 1, -beta, -alpha, 1)
        board.undo_move()
        if score > best:
            best = score
        if score > alpha:
            alpha = score
    return ai.nodes, best


def build_positions():
    positions = [('初始局面', Board())]
    b = Board()
    for fr, fc, tr, tc in [(7, 1, 7, 4), (0, 1, 2, 2), (7, 4, 3, 4),
                           (3, 0, 3, 4), (6, 4, 5, 4)]:
        b.make_move(Move(fr, fc, tr, tc))
    positions.append(('中局A', b))
    b2 = Board()
    for fr, fc, tr, tc in [(7, 7, 7, 4), (0, 7, 2, 6), (9, 7, 7, 7),
                           (0, 6, 2, 5), (6, 2, 5, 2)]:
        b2.make_move(Move(fr, fc, tr, tc))
    positions.append(('中局B', b2))
    return positions


if __name__ == '__main__':
    net = PolicyValueNet()
    net.load('model/weights.npz')

    def net_order(board, moves):
        probs, _ = net.predict(
            board_to_tensor(board).reshape(-1))
        scored = [(float(probs[m.tr * 9 + m.tc]), i, m)
                  for i, m in enumerate(moves)]
        scored.sort(key=lambda t: t[0], reverse=True)
        return [t[2] for t in scored]

    depth = 3
    print(f'固定搜索深度 {depth}, 比较两种排序的节点数:')
    tot_a = tot_b = 0
    for name, board in build_positions():
        ai_a = ChessAI('normal')
        n_a, _ = fixed_depth_search(ai_a, board, depth)
        ai_b = ChessAI('normal')
        n_b, _ = fixed_depth_search(ai_b, board, depth, net_order)
        tot_a += n_a
        tot_b += n_b
        ratio = (n_a - n_b) / n_a * 100
        print(f'  {name}: 手工排序 {n_a:>6} 节点 | 网络排序 {n_b:>6} 节点 '
              f'| 网络排序{"减少" if ratio>0 else "增加"} {abs(ratio):.0f}%')
    ratio = (tot_a - tot_b) / tot_a * 100
    print(f'  合计: 手工 {tot_a} | 网络 {tot_b} | '
          f'网络排序{"减少" if ratio>0 else "增加"} {abs(ratio):.0f}%')
