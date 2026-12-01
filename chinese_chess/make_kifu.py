# -*- coding: utf-8 -*-
"""
自动生成合法中文棋谱库：搜索引擎对弈，导出中文记谱 .txt
用法: python make_kifu.py --games 50 --time-ms 300
生成的棋谱每步都保证合法，可直接用于棋谱训练。
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from board import Board
from ai import ChessAI
from notation import move_notation


def gen_one_game(time_ms, rng, max_plies=120):
    board = Board()
    red = ChessAI('hard')
    black = ChessAI('hard')
    red.time_ms = time_ms
    black.time_ms = time_ms
    lines = []

    for ply in range(max_plies):
        legal = board.gen_legal_moves()
        if not legal:
            break

        # 前6步加点随机，让开局多样化；之后正常走
        if ply < 6:
            ai = red if board.side == 1 else black
            teacher = ai.choose_move(board)
            move = legal[rng.integers(len(legal))] if rng.random() < 0.5 else teacher
        else:
            ai = red if board.side == 1 else black
            move = ai.choose_move(board)

        if move is None:
            break
        lines.append(move_notation(board, move))
        board.make_move(move)
        # 三次重复判和: 结束这一局, 不要生成无限循环的棋谱
        if board.is_draw():
            break

    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=30)
    ap.add_argument('--time-ms', type=int, default=200)
    ap.add_argument('--out', default='kifu')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(2026)

    made = 0
    for g in range(args.games):
        lines = gen_one_game(args.time_ms, rng)
        if len(lines) < 10:
            continue
        path = os.path.join(args.out, f'auto_{made:03d}.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write("# 搜索引擎自对弈生成\n")
            f.write("\n".join(lines) + "\n")
        made += 1
        print(f"[{made}/{args.games}] {len(lines)} 步 -> {path}", flush=True)

    print(f"\n完成，共生成 {made} 个棋谱到 {args.out}/")


if __name__ == '__main__':
    main()
