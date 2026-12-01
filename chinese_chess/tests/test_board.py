# -*- coding: utf-8 -*-
"""规则引擎核心测试(无头)。运行: python -m tests.test_board"""
import os
import sys
import random

# 中文 Windows 控制台默认是 GBK(cp936), 最后一行打印 '✓' 会抛
# UnicodeEncodeError 并以退出码 1 结束, 让"全部测试通过"看起来像失败。
# 只加 errors='replace', 不强制改编码 —— 这样 cp936 控制台下中文照常显示,
# '✓' 变成 '?' 而不是让进程崩掉。
for _stream in ('stdout', 'stderr'):
    try:
        getattr(sys, _stream).reconfigure(errors='replace')
    except Exception:
        pass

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


def test_zobrist_matches_full_scan():
    """Board 增量维护的 zobrist 必须始终等于全盘扫描的结果。"""
    rng = random.Random(7)
    for trial in range(20):
        b = Board()
        assert b.zobrist == board_hash(b), '初始局面哈希不一致'
        for _ in range(50):
            moves = b.gen_legal_moves()
            if not moves:
                break
            m = rng.choice(moves)
            before = b.zobrist
            b.make_move(m)
            assert b.zobrist == board_hash(b), f'make 后不一致 trial={trial}'
            b.undo_move()
            assert b.zobrist == board_hash(b), f'undo 后不一致 trial={trial}'
            assert b.zobrist == before, 'undo 未还原哈希'
            b.make_move(m)
    print('test_zobrist_matches_full_scan OK')


def test_null_move_zobrist():
    """空着只翻转走子方, 且不进入局面历史(不能影响重复判和)。"""
    b = Board()
    h0, hist0 = b.zobrist, list(b.pos_history)
    b.make_null()
    assert b.zobrist == board_hash(b), '空着后哈希不一致'
    assert list(b.pos_history) == hist0, '空着污染了局面历史'
    assert b.position_repeats() == 0, '空着局面不该被计为重复'
    b.undo_null()
    assert b.zobrist == h0 and b.side == RED, '空着未还原'
    print('test_null_move_zobrist OK')


def test_repetition_and_draw():
    """同一局面出现三次才算和棋(中国象棋规则)。"""
    b = Board()
    # 用"马二进三 / 马8进7 / 马三退二 / 马7退8"走一个 4 手循环
    cyc = [(9, 7, 7, 6), (0, 7, 2, 6), (7, 6, 9, 7), (2, 6, 0, 7)]
    start = b.zobrist
    assert b.position_repeats() == 1
    assert not b.is_draw()
    for _ in range(1):
        for fr, fc, tr, tc in cyc:
            m = [x for x in b.gen_legal_moves()
                 if (x.fr, x.fc, x.tr, x.tc) == (fr, fc, tr, tc)]
            assert m, f'循环着法非法 {(fr, fc, tr, tc)}'
            b.make_move(m[0])
    # 回到起始局面(第 2 次)
    assert b.zobrist == start
    assert b.position_repeats() == 2, b.position_repeats()
    assert not b.is_draw(), '两次重复还不该判和'
    assert b.game_status() is None, b.game_status()
    for _ in range(1):
        for fr, fc, tr, tc in cyc:
            m = [x for x in b.gen_legal_moves()
                 if (x.fr, x.fc, x.tr, x.tc) == (fr, fc, tr, tc)]
            b.make_move(m[0])
    # 第 3 次 -> 判和
    assert b.position_repeats() == 3, b.position_repeats()
    assert b.is_draw()
    assert b.game_status() == 'draw', b.game_status()
    # 悔棋要把计数一并退回去
    for _ in range(4):
        b.undo_move()
    assert b.position_repeats() == 2, b.position_repeats()
    assert not b.is_draw()
    print('test_repetition_and_draw OK')


def test_copy_preserves_hash_and_history():
    b = Board()
    for fr, fc, tr, tc in [(9, 7, 7, 6), (0, 7, 2, 6)]:
        m = [x for x in b.gen_legal_moves()
             if (x.fr, x.fc, x.tr, x.tc) == (fr, fc, tr, tc)][0]
        b.make_move(m)
    c = b.copy()
    assert c.zobrist == b.zobrist == board_hash(c)
    assert list(c.pos_history) == list(b.pos_history)
    assert c.position_repeats() == b.position_repeats()
    # 副本上继续走子不能影响原局面
    mv = c.gen_legal_moves()[0]
    c.make_move(mv)
    assert b.zobrist == board_hash(b)
    assert len(c.pos_history) == len(b.pos_history) + 1
    print('test_copy_preserves_hash_and_history OK')


def test_engine_avoids_repetition_when_winning():
    """引擎在优势局面下不应该再反复走回同一个局面。

    回归对象: 补上重复判和之前, 引擎在"炮仕胜单士"里 200 手只出现 11 个
    不同局面、同一局面重复 25 次, 毫无进展。
    """
    b = Board("3k1a3/9/9/9/9/9/9/9/9/3AK1C2 r - - 0 1")
    ai = ChessAI('normal')
    ai.time_ms = 200
    seen = {}
    seen[b.zobrist] = 1
    worst = 1
    for _ in range(60):
        if not b.gen_legal_moves() or b.is_draw():
            break
        m = ai.choose_move(b)
        if m is None:
            break
        b.make_move(m)
        seen[b.zobrist] = seen.get(b.zobrist, 0) + 1
        worst = max(worst, seen[b.zobrist])
    assert worst <= 2, f'同一局面出现了 {worst} 次, 引擎仍在原地循环'
    print(f'test_engine_avoids_repetition_when_winning OK '
          f'(60 手内最多重复 {worst} 次, {len(seen)} 个不同局面)')


def test_perft_matches_known_values():
    """perft: 从开局局面数合法着法总数, 与象棋公认值逐层对比。

    这是"合法性判断"唯一可靠的硬基准。任何动着法生成 / 将军判断 / 牵制判断
    的代码, 改完都必须先让这里通过 —— 否则错误会表现为"偶尔走出一步非法着法",
    下棋时几乎不可能发现。depth 4 能查出绝大多数微妙错误。

    depth 1~3 很快(约 0.4 秒), 每次跑; depth 4 要 15 秒左右,
    需要时设环境变量 CHESS_PERFT_DEEP=1 才跑。
    """
    KNOWN = {1: 44, 2: 1920, 3: 79666, 4: 3290240}

    def perft(bd, depth):
        moves = bd.gen_legal_moves()
        if depth == 1:
            return len(moves)
        total = 0
        for m in moves:
            bd.make_move(m)
            total += perft(bd, depth - 1)
            bd.undo_move()
        return total

    depths = [1, 2, 3]
    if os.environ.get('CHESS_PERFT_DEEP') == '1':
        depths.append(4)
    for d in depths:
        n = perft(Board(), d)
        assert n == KNOWN[d], f'perft({d}) = {n}, 应为 {KNOWN[d]}'
    print(f'test_perft_matches_known_values OK '
          f'(depth {" ".join(str(d) for d in depths)} 全部吻合公认值)')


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
    test_zobrist_matches_full_scan()
    test_null_move_zobrist()
    test_repetition_and_draw()
    test_copy_preserves_hash_and_history()
    test_engine_avoids_repetition_when_winning()
    test_perft_matches_known_values()
    print('\n全部测试通过 ✓')
