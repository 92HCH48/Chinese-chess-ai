# -*- coding: utf-8 -*-
"""
棋力评估: 让不同 AI 模式互打, 统计胜负。
为保证公平, 每盘用相同的随机开局序列, 双方轮流执先。
结果: 胜=+1 / 和=0 / 负=-1 (从先手方角度), 并给出各模式得分率。
"""

import argparse

import numpy as np

from board import Board, RED
from player import make_player


def play_game(red_cfg, black_cfg, opening_moves, ply_cap=140):
    """返回 red 结果: 1 红胜, -1 黑胜, 0 和。"""
    board = Board()
    red = make_player(red_cfg)
    black = make_player(black_cfg)

    # 固定随机开局, 保证双方面对相同局面
    for m in opening_moves:
        board.make_move(m)

    for _ in range(ply_cap):
        # 三次重复局面判和: 补上这条之前, 双方会一直循环到步数上限,
        # 让"判和"变成掩盖引擎死循环的兜底。
        if board.is_draw():
            return 0
        player = red if board.side == RED else black
        mv = player.choose_move(board)
        if mv is None:
            return 1 if board.side != RED else -1
        board.make_move(mv)
    return 0  # 超过步数上限, 判和


def random_opening(n_plies, seed):
    board = Board()
    rng = np.random.default_rng(seed)
    moves = []
    for _ in range(n_plies):
        legal = board.gen_legal_moves()
        m = legal[rng.integers(len(legal))]
        moves.append(m)
        board.make_move(m)
    return moves


def matchup(cfg_a, cfg_b, n_games, opening_plies=6):
    """A 与 B 各下 n_games 盘, 交替先后手。返回 (A胜, 和, A负)。"""
    aw = draws = al = 0
    for g in range(n_games):
        # 同一对局(g//2)共用同一个随机开局, 让 A/B 在完全相同的局面下各执先
        # 一次 —— 这才是 docstring 承诺的"每盘用相同的随机开局序列, 双方轮流
        # 执先"。原来的 seed=1000+g 让每盘开局都不同、一局只用一次, 配对比较
        # 失效(实测 8 盘得到 8 个不同开局)。
        opening = random_opening(opening_plies, seed=1000 + g // 2)
        if g % 2 == 0:
            res = play_game(cfg_a, cfg_b, opening)  # A 执红
            if res == 1: aw += 1
            elif res == -1: al += 1
            else: draws += 1
        else:
            res = play_game(cfg_b, cfg_a, opening)  # B 执红
            if res == -1: aw += 1
            elif res == 1: al += 1
            else: draws += 1
    return aw, draws, al


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=8)
    ap.add_argument('--time-ms', type=int, default=80)
    args = ap.parse_args()

    net = {'mode': 'net'}
    search = {'mode': 'search', 'level': 'normal', 'time_ms': args.time_ms}
    hybrid = {'mode': 'hybrid', 'max_depth': 4, 'time_ms': args.time_ms,
              'blend': 0.2}

    pairs = [
        ('纯网络', net, '纯搜索', search),
        ('混合', hybrid, '纯搜索', search),
        ('混合', hybrid, '纯网络', net),
    ]
    for an, ac, bn, bc in pairs:
        w, d, l = matchup(ac, bc, args.games)
        rate = (w + 0.5 * d) / args.games * 100
        print(f'{an} vs {bn}: {an}胜{w} 和{d} {an}负{l} | {an}得分率 {rate:.0f}%',
              flush=True)
