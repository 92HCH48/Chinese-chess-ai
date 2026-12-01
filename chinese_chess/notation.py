# -*- coding: utf-8 -*-
"""
中式象棋记谱: 如 炮二平五、马二进三。
红方: 列从红方右手边(屏幕右侧, c=8)向左数, 用 一~九;
黑方: 列从黑方右手边(屏幕左侧, c=0)向左数, 用 1~9。

注意: 原来的 _col_name 把两边的列号都写反了 —— 走法显示和 kifu_parser 的
解析方向相反, 于是同一局面 44 个合法着法里 42 个"来回转换"会变成另一个合法
着法(如 炮二平五 被写成 炮八平五), make_kifu.py 生成的棋谱也因此几乎全是错的。
下面的方向与 parse_chinese_move 以及大师棋谱一致。
"""

from board import Board, RED, BLACK, HEIGHT, WIDTH

_CN = '零一二三四五六七八九'


def _col_name(c, side):
    if side == RED:
        # 红方右手边是屏幕右侧 c=8 -> 一, 中线 c=4 -> 五, 最左 c=0 -> 九
        return _CN[9 - c]
    # 黑方右手边是屏幕左侧 c=0 -> 1, 中线 c=4 -> 5, 最右 c=8 -> 9
    return str(c + 1)


def _num_name(n, side):
    return _CN[n] if side == RED else str(n)


def move_notation(board, m):
    p = board.grid[m.fr][m.fc]
    side = Board.side_of(p)
    kind = p.lower()
    # 黑方用字: 将 士 象 马 车 炮 卒; 红方用字: 帅 仕 相 马 车 炮 兵
    name = {'k': '将', 'a': '士', 'b': '象', 'n': '马',
            'r': '车', 'c': '炮', 'p': '卒'}[kind]
    if side == RED:  # 红方用字
        name = {'k': '帅', 'a': '仕', 'b': '相', 'p': '兵'}.get(kind, name)

    # 同列是否存在同方同种棋子(如双车同列): 用 前/后 代替列号
    same_col = [r for r in range(HEIGHT)
                if board.grid[r][m.fc] != '.' and r != m.fr
                and Board.side_of(board.grid[r][m.fc]) == side
                and board.grid[r][m.fc].lower() == kind]
    if same_col:
        # 以该方进攻方向定义前后: 红方行号小者为前
        if side == RED:
            prefix = '前' if m.fr < same_col[0] else '后'
        else:
            prefix = '前' if m.fr > same_col[0] else '后'
        head = prefix + name
    else:
        head = name + _col_name(m.fc, side)

    dr, dc = m.tr - m.fr, m.tc - m.fc
    if dc == 0 and dr == 0:
        return head

    # 平 / 进 / 退
    if dr == 0:
        return head + '平' + _col_name(m.tc, side)

    forward = (dr < 0) if side == RED else (dr > 0)
    action = '进' if forward else '退'

    # 斜走类(马/象/士): 数字为目标列; 直线类: 数字为行进步数
    if kind in ('n', 'b', 'a'):
        return head + action + _col_name(m.tc, side)
    return head + action + _num_name(abs(dr), side)
