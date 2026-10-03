# -*- coding: utf-8 -*-
"""规则引擎核心测试(无头)。运行: python -m tests.test_board"""
import os
import sys
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from board import Board, RED, BLACK, INIT_FEN
from ai import ChessAI, board_hash


def test_init_piece_count():
    b = Board()
    red = sum(1 for r in range(10) for c in range(9) if b.grid[r][c].isupper())
    black = sum(1 for r in range(10) for c in range(9) if b.grid[r][c].islower())
    assert red == 16 and black == 16, (red, black)
    assert b.find_king(RED) == (9, 4)
    assert b.find_king(BLACK) == (0, 4)
    print('test_init_piece_count OK')


def test_initial_legal_move_count():
    b = Board()
    # 开局红方合法走法应为 44 种(标准值)
    moves = b.gen_legal_moves()
    assert len(moves) == 44, f'开局走法数={len(moves)}, 期望44'
    print('test_initial_legal_move_count OK (44)')


def test_horse_block_leg():
    # 蹩马腿: 红右马 (9,7), 左边有兵在 (9,6)? 初始马(9,1)/(9,7)
    # 马在(9,7), 上跳受 (7,6)/(7,8): 腿位(8,7)为空 -> 可走(7,8),(7,6)
    b = Board()
    mvs = [m for m in b.gen_piece_moves(9, 7)]
    targets = {(m.tr, m.tc) for m in mvs}
    assert targets == {(7, 6), (7, 8)}, targets
    # 垫马腿
    b.grid[8][7] = 'P'
    mvs = [m for m in b.gen_piece_moves(9, 7)]
    assert mvs == [], mvs
    print('test_horse_block_leg OK')


def test_elephant_eye_and_river():
    # 红相(9,2) 可飞到(7,0)/(7,4), 象眼(8,1)/(8,3)空
    b = Board()
    targets = {(m.tr, m.tc) for m in b.gen_piece_moves(9, 2)}
    assert targets == {(7, 0), (7, 4)}, targets
    # 塞象眼
    b.grid[8][3] = 'P'
    targets = {(m.tr, m.tc) for m in b.gen_piece_moves(9, 2)}
    assert targets == {(7, 0)}, targets
    # 相不过河: 把相放(5,2), 向(3,4)越河应禁止
    b2 = Board()
    b2.grid[9][2] = '.'
    b2.grid[5][2] = 'B'
    targets = {(m.tr, m.tc) for m in b2.gen_piece_moves(5, 2)}
    assert all(tr >= 5 for tr, tc in targets), targets
    print('test_elephant_eye_and_river OK')


def test_cannon_capture():
    b = Board()
    # 红炮(7,1), 隔一个炮架才能吃
    mvs = b.gen_piece_moves(7, 1)
    caps = [(m.tr, m.tc) for m in mvs if m.captured != '.']
    # 列1棋子分布(从上): n(0),空,c(2),空,空,空,空,C(7),空,N(9)
    # 炮在(7,1)向上平移至(3,1); 再隔(2,1)的黑炮这个炮架吃到(0,1)的马
    assert (0, 1) in caps, caps
    # 空走只能走到空格, (2,1)是黑炮所在点不能平移
    noncap = [(m.tr, m.tc) for m in mvs if m.captured == '.']
    assert (2, 1) not in noncap
    assert (3, 1) in noncap  # (3,1)确实是空点
    print('test_cannon_capture OK')


def test_pawn_river():
    b = Board()
    # 红兵(6,0) 未过河只能前进到(5,0)
    targets = {(m.tr, m.tc) for m in b.gen_piece_moves(6, 0)}
    assert targets == {(5, 0)}, targets
    # 过河后可横走
    b.grid[6][0] = '.'
    b.grid[4][0] = 'P'
    targets = {(m.tr, m.tc) for m in b.gen_piece_moves(4, 0)}
    assert targets == {(3, 0), (4, 1)}, targets
    print('test_pawn_river OK')


def test_kings_face():
    # 清空中间列让将帅照面 -> 红方被将军
    b = Board()
    b.grid[7][1] = '.'
    b.grid[7][7] = '.'
    # 初始将帅在列4, 中间有黑士(2,4)挡住 -> 不照面
    assert not b.kings_facing()
    # 清空列4上所有遮挡 -> 照面
    for r in range(1, 9):
        b.grid[r][4] = '.'
    assert b.kings_facing()
    assert b.in_check(RED)
    print('test_kings_face OK')


def test_hash_incremental():
    rng = random.Random(1)
    for trial in range(30):
        b = Board()
        ai = ChessAI('hard')
        ai.hashv = board_hash(b)
        for _ in range(40):
            moves = b.gen_legal_moves()
            if not moves:
                break
            m = rng.choice(moves)
            b.make_move(m)
            ai._hash_update(b, m, True)
            assert ai.hashv == board_hash(b), f'make后hash不一致 trial={trial}'
            b.undo_move()
            ai._hash_update(b, m, False)
            assert ai.hashv == board_hash(b), f'undo后hash不一致 trial={trial}'
            # 正式重新走子继续深入
            b.make_move(m)
            ai._hash_update(b, m, True)
    print('test_hash_incremental OK')


def test_checkmate_example():
    # 简单杀: 黑车沉底贴帅(借将力)
    # 构造: 红帅(9,4), 黑车(8,4)将军, 红方无子可垫且帅无路?
    # 白脸将约束: 黑将(0,4), 列4若清空则红帅不能上下走(照面)。
    b = Board()
    # 清空大部分棋子
    for r in range(10):
        for c in range(9):
            b.grid[r][c] = '.'
    b.grid[0][4] = 'k'
    b.grid[9][4] = 'K'
    b.grid[8][4] = 'r'
    b.side = RED
    assert b.in_check(RED)
    moves = b.gen_legal_moves()
    # 帅左右走: (9,3)/(9,5) 是否还在车的攻击? 车在(8,4)攻击(9,4)和整列,
    # 左右走脱离车攻击, 且不与黑将照面(列不同) -> 可走, 不是杀。
    # 换成双车:
    b.grid[8][3] = 'r'
    b.grid[8][5] = 'r'
    moves = b.gen_legal_moves()
    assert moves == [], moves  # 无处可逃, 将杀
    print('test_checkmate_example OK')


def test_ai_returns_legal():
    b = Board()
    ai = ChessAI('easy')
    m = ai.choose_move(b)
    assert m is not None
    legal = b.gen_legal_moves()
    assert any(m.fr == x.fr and m.fc == x.fc and m.tr == x.tr and m.tc == x.tc
               for x in legal)
    print('test_ai_returns_legal OK')


if __name__ == '__main__':
    test_init_piece_count()
    test_initial_legal_move_count()
    test_horse_block_leg()
    test_elephant_eye_and_river()
    test_cannon_capture()
    test_pawn_river()
    test_kings_face()
    test_hash_incremental()
    test_checkmate_example()
    test_ai_returns_legal()
    print('\n全部测试通过 ✓')
