# -*- coding: utf-8 -*-
"""局面评估: 棋子价值 + 位置价值表(PST)。分值以红方视角(正=红优)。"""

from board import RED, BLACK, HEIGHT, WIDTH

PIECE_VALUE = {
    'P': 100, 'N': 400, 'C': 450, 'R': 900, 'A': 200, 'B': 200, 'K': 10000,
}

# 位置加成表(红方, row=9 为红方底线); 黑方按行镜像取值
PST = {
    'P': [
        [9, 9, 9, 11, 13, 11, 9, 9, 9],
        [19, 24, 34, 42, 44, 42, 34, 24, 19],
        [19, 24, 32, 37, 37, 37, 32, 24, 19],
        [19, 23, 27, 29, 30, 29, 27, 23, 19],
        [14, 18, 20, 27, 29, 27, 20, 18, 14],
        [7, 0, 13, 0, 16, 0, 13, 0, 7],
        [7, 0, 7, 0, 15, 0, 7, 0, 7],
        # 红兵只在第 0~6 行, 黑兵经 HEIGHT-1-r 镜像后同样只索引到第 6 行,
        # 所以下面三行永远不会被读到(原来残留 (7,3)(7,4)(7,5) 等非零值,
        # 容易被误认为有效位置分)。清零以免误导。
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
    ],
    'N': [
        [90, 90, 90, 96, 90, 96, 90, 90, 90],
        [90, 96, 103, 97, 94, 97, 103, 96, 90],
        [92, 98, 99, 103, 104, 103, 99, 98, 92],
        [93, 108, 100, 107, 100, 107, 100, 108, 93],
        [90, 100, 99, 103, 104, 103, 99, 100, 90],
        [90, 98, 101, 102, 103, 102, 101, 98, 90],
        [92, 94, 98, 95, 98, 95, 98, 94, 92],
        [93, 92, 94, 95, 92, 95, 94, 92, 93],
        [85, 90, 92, 93, 78, 93, 92, 90, 85],
        [88, 85, 90, 88, 90, 88, 90, 85, 88],
    ],
    'R': [
        [206, 208, 207, 213, 214, 213, 207, 208, 206],
        [206, 212, 209, 216, 233, 216, 209, 212, 206],
        [206, 208, 207, 214, 216, 214, 207, 208, 206],
        [206, 213, 213, 216, 216, 216, 213, 213, 206],
        [208, 211, 211, 214, 215, 214, 211, 211, 208],
        [208, 212, 212, 214, 215, 214, 212, 212, 208],
        [204, 209, 204, 212, 214, 212, 204, 209, 204],
        [198, 208, 204, 212, 212, 212, 204, 208, 198],
        [200, 208, 206, 212, 200, 212, 206, 208, 200],
        [194, 206, 204, 212, 182, 212, 204, 206, 194],
    ],
    'C': [
        [100, 100, 96, 91, 90, 91, 96, 100, 100],
        [98, 98, 96, 92, 89, 92, 96, 98, 98],
        [97, 97, 96, 91, 92, 91, 96, 97, 97],
        [96, 95, 98, 96, 99, 96, 98, 95, 96],
        [96, 96, 96, 96, 100, 96, 96, 96, 96],
        [95, 96, 99, 96, 100, 96, 99, 96, 95],
        [96, 96, 96, 96, 96, 96, 96, 96, 96],
        [97, 96, 100, 99, 101, 99, 100, 96, 97],
        [96, 97, 98, 98, 98, 98, 98, 97, 96],
        [96, 96, 97, 99, 100, 99, 97, 96, 96],
    ],
    'A': [
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        # 红仕只能走 (9,3)(9,5)(8,4)(7,3)(7,5)。原来的非零项落在
        # (8,3)(8,5)(9,4) —— 那是士永远站不到的格子, 所以整张表失效,
        # 仕的位置分恒为 0。下面把分值放回真正可达的五个点。
        [0, 0, 0, 20, 0, 20, 0, 0, 0],   # (7,3)(7,5) 前压的仕
        [0, 0, 0, 0, 23, 0, 0, 0, 0],    # (8,4) 九宫中心, 最佳
        [0, 0, 0, 20, 0, 20, 0, 0, 0],   # (9,3)(9,5) 原位
    ],
    'B': [
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        # 红相可达 (9,2)(9,6)(7,0)(7,4)(7,8)(5,2)(5,6)。原来的非零项在
        # (6,2)(6,6)(8,2)(8,6) 都是相走不到的格子, 5 个里只有 (7,4) 有效。
        [0, 0, 20, 0, 0, 0, 20, 0, 0],   # (5,2)(5,6) 河头象
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 20, 0, 0, 0, 0],    # (7,4) 中象
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 18, 0, 0, 0, 18, 0, 0],   # (9,2)(9,6) 原位
    ],
    'K': [
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 5, 5, 5, 0, 0, 0],
        [0, 0, 0, 5, 8, 5, 0, 0, 0],
    ],
}

# 红方棋子类型 -> 索引
_PIECE_INDEX = {'K': 0, 'A': 1, 'B': 2, 'N': 3, 'R': 4, 'C': 5, 'P': 6}


def evaluate(board):
    """红方视角静态分: 子力 + PST + 协调性 + 将帅安全 + 分阶段。"""
    score = 0
    # ---- 分阶段因子: 根据大子(车马炮)剩余量 ----
    major_total = 0
    for r in range(HEIGHT):
        for c in range(WIDTH):
            p = board.grid[r][c]
            if p != '.' and p.lower() in ('r', 'n', 'c'):
                major_total += 1
    # 满盘12个大子(双方各6), phase=1为开局, 0为残局
    phase = min(1.0, major_total / 12.0)

    # ---- 基础: 子力 + PST ----
    for r in range(HEIGHT):
        for c in range(WIDTH):
            p = board.grid[r][c]
            if p == '.':
                continue
            kind = p.upper()
            val = PIECE_VALUE[kind]
            if p.isupper():  # 红方
                score += val + PST[kind][r][c]
            else:           # 黑方: 位置表行镜像
                score -= val + PST[kind][HEIGHT - 1 - r][c]

    # ---- 过河兵深入敌阵奖励(残局中权重更高) ----
    pawn_bonus = 0
    for c in range(WIDTH):
        for r in range(HEIGHT):
            p = board.grid[r][c]
            if p == 'P' and r <= 4:
                pawn_bonus += (5 - r) * 18
            elif p == 'p' and r >= 5:
                pawn_bonus -= (r - 4) * 18
    # 残局中兵价值放大(phase=0时x1.5, phase=1时x1.0)
    score += int(pawn_bonus * (1.0 + 0.5 * (1.0 - phase)))

    # ---- 棋子协调性 ----
    red_rook_file_bonus = 0
    black_rook_file_bonus = 0
    red_knight_mobility = 0
    black_knight_mobility = 0
    for r in range(HEIGHT):
        for c in range(WIDTH):
            p = board.grid[r][c]
            if p == 'R':
                # 车占肋道(4、5路)加分, 残局更明显
                if c in (3, 4, 5):
                    red_rook_file_bonus += 15
            elif p == 'r':
                if c in (3, 4, 5):
                    black_rook_file_bonus += 15
            elif p == 'N':
                # 马的前进点通畅度(简化: 统计合法目标格数)
                mobility = _knight_mobility(board, r, c, True)
                red_knight_mobility += mobility
            elif p == 'n':
                mobility = _knight_mobility(board, r, c, False)
                black_knight_mobility += mobility
    score += (red_rook_file_bonus - black_rook_file_bonus)
    score += (red_knight_mobility - black_knight_mobility) * 3

    # ---- 将帅安全 ----
    king_safety = _king_safety(board)
    score += king_safety

    # ---- 对手压制风险: 对方大子深入己方半场/逼近九宫要扣分 ----
    pressure = _invasion_pressure(board)
    score += pressure

    return score


def _invasion_pressure(board):
    """检测大子(车马炮)侵入对方区域的压制力(红方视角, 正=红方压制黑方)。"""
    red_pressure = 0
    black_pressure = 0
    for r in range(HEIGHT):
        for c in range(WIDTH):
            p = board.grid[r][c]
            if p == '.':
                continue
            kind = p.lower()
            if kind not in ('r', 'n', 'c'):
                continue
            weight = {'r': 12, 'n': 8, 'c': 10}[kind]

            if p.isupper():
                # 红子在黑方半场(r<=4): 越靠近黑九宫(r=0,c=4)压制越强
                if r <= 4:
                    depth = 5 - r                    # 1..5
                    dist_palace = abs(c - 4)         # 到中路距离
                    red_pressure += weight * depth // 3
                    if dist_palace <= 2 and r <= 2:
                        red_pressure += weight       # 已压到九宫附近
            else:
                # 黑子在红方半场(r>=5)
                if r >= 5:
                    depth = r - 4
                    dist_palace = abs(c - 4)
                    black_pressure += weight * depth // 3
                    if dist_palace <= 2 and r >= 7:
                        black_pressure += weight
    return red_pressure - black_pressure


def _knight_mobility(board, r, c, is_red):
    """简易马机动性: 统计不受蹩腿的目标格数量(最多8)。"""
    deltas = [(-2, -1, -1, 0), (-2, 1, -1, 0),
              (2, -1, 1, 0), (2, 1, 1, 0),
              (-1, -2, 0, -1), (-1, 2, 0, 1),
              (1, -2, 0, -1), (1, 2, 0, 1)]
    count = 0
    for dr, dc, br, bc in deltas:
        nr, nc = r + dr, c + dc
        block_r, block_c = r + br, c + bc
        if not (0 <= nr < HEIGHT and 0 <= nc < WIDTH):
            continue
        if not (0 <= block_r < HEIGHT and 0 <= block_c < WIDTH):
            continue
        if board.grid[block_r][block_c] != '.':
            continue  # 蹩马腿
        count += 1
    return count


def _king_safety(board):
    """将帅安全评估(红方视角, 正=红帅安全)。"""
    safety = 0

    # 红帅(r=9, c=4): 统计九宫内红方保护子(士象)
    red_guard = 0
    for r in range(7, 10):
        for c in range(3, 6):
            p = board.grid[r][c]
            if p in ('A', 'B'):
                red_guard += 1
    # 帅前方遮挡(同列上方是否有子)
    red_shield = 0
    for r in range(7, 9):
        if board.grid[r][4] != '.':
            red_shield += 1

    # 黑将(r=0, c=4): 同理
    black_guard = 0
    for r in range(0, 3):
        for c in range(3, 6):
            p = board.grid[r][c]
            if p in ('a', 'b'):
                black_guard += 1
    black_shield = 0
    for r in range(1, 3):
        if board.grid[r][4] != '.':
            black_shield += 1

    safety += (red_guard - black_guard) * 10
    safety += (red_shield - black_shield) * 8

    # 将帅暴露: 九宫内无士象保护时扣分
    if red_guard == 0:
        safety -= 30
    if black_guard == 0:
        safety += 30

    return safety
