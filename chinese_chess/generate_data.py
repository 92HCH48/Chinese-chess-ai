# -*- coding: utf-8 -*-
"""
知识蒸馏数据生成器 (改进版, 不依赖终局):
让搜索引擎在"带随机性"的自对弈中产生多样化局面;
每个局面记录:
  - 棋盘输入张量 (15,10,9)
  - 老师推荐走法的目标点 (策略标签 0..89)
  - 老师搜索分映射出的胜率 (价值标签 -1..1, 当前走子方视角)
每一步都产生样本, 无需等将杀, 因此无和棋浪费。
输出 .npz。
"""

import os
import time

import numpy as np

from board import Board, RED, BLACK
from ai import ChessAI
from encode import board_to_tensor, move_target_index


def score_to_value(score, scale=600.0):
    """搜索分 -> [-1,1] 胜率。"""
    return float(np.tanh(score / scale))


def play_one_game(teacher_level='normal', plies=70, time_ms=60,
                  opening_random=0.55, mid_random=0.15, rng=None):
    """下一盘(固定步数), 返回样本列表。"""
    if rng is None:
        rng = np.random.default_rng()
    board = Board()
    ai = ChessAI(teacher_level)
    ai.time_ms = time_ms

    samples = []
    for ply in range(plies):
        legal = board.gen_legal_moves()
        if not legal:
            break

        # 老师的(贪心)推荐与局面分 —— 作为标签
        teacher_move = ai.choose_move(board)
        if teacher_move is None:
            break
        teacher_score = getattr(ai, 'last_score', 0.0)

        tensor = board_to_tensor(board)
        target = move_target_index(teacher_move)
        value = score_to_value(teacher_score)
        samples.append((tensor, target, value))

        # 实际对局走子: 加入随机以产生多样化局面
        rand_p = opening_random if ply < 8 else mid_random
        if rng.random() < rand_p:
            move = legal[rng.integers(len(legal))]
        else:
            move = teacher_move
        board.make_move(move)

    return samples


def generate_dataset(n_games, out_path, teacher_level='normal',
                     plies=70, time_ms=60, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys_policy, ys_value = [], [], []
    t0 = time.time()
    for g in range(n_games):
        samples = play_one_game(teacher_level, plies=plies,
                                time_ms=time_ms, rng=rng)
        for tensor, target, value in samples:
            xs.append(tensor)
            ys_policy.append(target)
            ys_value.append(value)
        done = g + 1
        if done % 2 == 0 or done == n_games:
            print(f'已完成 {done}/{n_games} 局, 累计样本 {len(xs)}, '
                  f'用时 {time.time()-t0:.0f}s', flush=True)

    X = np.stack(xs).astype(np.float32)
    P = np.array(ys_policy, dtype=np.int64)
    V = np.array(ys_value, dtype=np.float32)
    np.savez_compressed(out_path, X=X, policy=P, value=V)
    print(f'保存到 {out_path}: X{X.shape}, policy{P.shape}, value{V.shape}',
          flush=True)
    return out_path


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=30)
    ap.add_argument('--time-ms', type=int, default=60)
    ap.add_argument('--plies', type=int, default=70)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=str, default='data/distill.npz')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    generate_dataset(args.games, args.out, time_ms=args.time_ms,
                     plies=args.plies, seed=args.seed)
