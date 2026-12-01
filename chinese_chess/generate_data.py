# -*- coding: utf-8 -*-
"""
知识蒸馏数据生成器 (不依赖终局):
让搜索引擎在"带随机性"的自对弈中产生多样化局面; 每个局面记录:
  - 棋盘输入张量 (15,10,9) uint8
  - 老师推荐走法的目标点 (策略标签 0..89)
  - 老师搜索分映射出的胜率 (价值标签 -1..1, **当前走子方视角**)
  - 合法目标格掩码 (90,) uint8
每一步都产生样本, 无需等将杀, 因此无和棋浪费。输出 .npz。

关于"老师":
  价值标签就是老师搜索分的压缩。老师的搜索越深, 标签里包含的战术信息越多,
  学生网络才可能比手工评估更强。默认的 time_ms=60 对 'normal'(3 层) 往往
  不够, 会退化成浅搜索 —— 想让价值头真正有用, 请显式加大
  --teacher-depth 和 --teacher-time-ms。
"""

import os
import time

import numpy as np

from board import Board, RED, BLACK
from ai import ChessAI
from encode import board_to_tensor, move_target_index, legal_mask_from_moves


def score_to_value(score, scale=600.0):
    """搜索分 -> [-1,1]。与 player.VALUE_SCALE 必须保持一致。"""
    return float(np.tanh(score / scale))


def play_one_game(teacher_level='normal', plies=70, time_ms=60,
                  opening_random=0.55, mid_random=0.15, rng=None,
                  teacher_depth=None):
    """下一盘(固定步数), 返回 [(tensor_u8, target, value, legal_u8), ...]。"""
    if rng is None:
        rng = np.random.default_rng()
    board = Board()
    ai = ChessAI(teacher_level)
    ai.time_ms = time_ms
    if teacher_depth:
        ai.max_depth = teacher_depth

    samples = []
    for ply in range(plies):
        legal = board.gen_legal_moves()
        if not legal:
            break
        if board.is_draw():
            break

        # 老师的(贪心)推荐与局面分 —— 作为标签
        teacher_move = ai.choose_move(board)
        if teacher_move is None:
            break
        teacher_score = getattr(ai, 'last_score', 0.0)

        samples.append((board_to_tensor(board, dtype=np.uint8),
                        move_target_index(teacher_move),
                        score_to_value(teacher_score),
                        legal_mask_from_moves(legal)))

        # 实际对局走子: 加入随机以产生多样化局面
        rand_p = opening_random if ply < 8 else mid_random
        if rng.random() < rand_p:
            move = legal[rng.integers(len(legal))]
        else:
            move = teacher_move
        board.make_move(move)

    return samples


def generate_dataset(n_games, out_path, teacher_level='normal',
                     plies=70, time_ms=60, seed=0, teacher_depth=None):
    rng = np.random.default_rng(seed)
    xs, ys_policy, ys_value, ys_legal, ys_group = [], [], [], [], []
    t0 = time.time()
    for g in range(n_games):
        samples = play_one_game(teacher_level, plies=plies,
                                time_ms=time_ms, rng=rng,
                                teacher_depth=teacher_depth)
        for tensor, target, value, legal in samples:
            xs.append(tensor)
            ys_policy.append(target)
            ys_value.append(value)
            ys_legal.append(legal)
            ys_group.append(g)
        done = g + 1
        if done % 2 == 0 or done == n_games:
            print(f'已完成 {done}/{n_games} 局, 累计样本 {len(xs)}, '
                  f'用时 {time.time()-t0:.0f}s', flush=True)

    if not xs:
        raise SystemExit('没有生成任何样本')

    X = np.stack(xs)                      # uint8, 省 4 倍内存
    P = np.array(ys_policy, dtype=np.int64)
    V = np.array(ys_value, dtype=np.float32)
    L = np.stack(ys_legal)
    G = np.array(ys_group, dtype=np.int32)
    np.savez_compressed(out_path, X=X, policy=P, value=V, legal=L, group=G)
    print(f'保存到 {out_path}: X{X.shape} {X.nbytes/1e6:.1f}MB, '
          f'policy{P.shape}, value{V.shape}, legal{L.shape}, group{G.shape}',
          flush=True)
    print(f'  价值标签分布: mean={V.mean():+.3f} std={V.std():.3f} '
          f'|饱和(|v|>0.95)比例={float((np.abs(V) > 0.95).mean()):.1%}',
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
    ap.add_argument('--teacher-level', type=str, default='normal',
                    choices=['easy', 'normal', 'hard'])
    ap.add_argument('--teacher-depth', type=int, default=None,
                    help='老师的最大搜索层数(不填用难度默认值); 层数越深, '
                         '价值标签里的战术信息越多')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    generate_dataset(args.games, args.out, teacher_level=args.teacher_level,
                     time_ms=args.time_ms, plies=args.plies, seed=args.seed,
                     teacher_depth=args.teacher_depth)
