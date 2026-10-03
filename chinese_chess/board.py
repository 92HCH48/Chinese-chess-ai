# -*- coding: utf-8 -*-
"""
中国象棋规则引擎
棋盘: 10行 x 9列。row=0 为黑方底线(上方), row=9 为红方底线(下方)。
棋子编码: 大写=红方(R, 人类), 小写=黑方(b, AI)
  K/k 将帅  A/a 仕士  B/b 相象  N/n 马  R/r 车  C/c 炮  P/p 兵卒
"""

RED = 1
BLACK = -1

WIDTH = 9
HEIGHT = 10

INIT_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR r - - 0 1"

PIECE_CHARS = {
    'K': '帅', 'A': '仕', 'B': '相', 'N': '马', 'R': '车', 'C': '炮', 'P': '兵',
    'k': '将', 'a': '士', 'b': '象', 'n': '马', 'r': '车', 'c': '炮', 'p': '卒',
}


class Move:
    __slots__ = ('fr', 'fc', 'tr', 'tc', 'captured')

    def __init__(self, fr, fc, tr, tc, captured='.'):
        self.fr = fr
        self.fc = fc
        self.tr = tr
        self.tc = tc
        self.captured = captured

    def uci(self):
        return f"{chr(ord('a') + self.fc)}{9 - self.fr}{chr(ord('a') + self.tc)}{9 - self.tr}"

    def __repr__(self):
        cap = '' if self.captured == '.' else f"x{self.captured}"
        return f"Move({self.fr},{self.fc}->{self.tr},{self.tc}{cap})"


class Board:
    def __init__(self, fen=INIT_FEN):
        self.grid = [['.' for _ in range(WIDTH)] for _ in range(HEIGHT)]
        self.side = RED
        self.history = []
        self.load_fen(fen)

    # ---------- FEN ----------
    def load_fen(self, fen):
        parts = fen.split()
        rows = parts[0].split('/')
        for r, line in enumerate(rows):
            c = 0
            for ch in line:
                if ch.isdigit():
                    c += int(ch)
                else:
                    self.grid[r][c] = ch
                    c += 1
        self.side = RED if parts[1] == 'r' else BLACK

    def to_fen(self):
        lines = []
        for row in self.grid:
            s, empty = '', 0
            for ch in row:
                if ch == '.':
                    empty += 1
                else:
                    if empty:
                        s += str(empty)
                        empty = 0
                    s += ch
            if empty:
                s += str(empty)
            lines.append(s)
        return '/'.join(lines) + (' r' if self.side == RED else ' b')

    def copy(self):
        b = Board.__new__(Board)
        b.grid = [row[:] for row in self.grid]
        b.side = self.side
        b.history = list(self.history)
        return b

    # ---------- 工具 ----------
    @staticmethod
    def side_of(piece):
        if piece == '.':
            return 0
        return RED if piece.isupper() else BLACK

    def in_board(self, r, c):
        return 0 <= r < HEIGHT and 0 <= c < WIDTH

    def find_king(self, side):
        target = 'K' if side == RED else 'k'
        for r in range(HEIGHT):
            for c in range(WIDTH):
                if self.grid[r][c] == target:
                    return r, c
        return None

    def in_palace(self, r, c, side):
        if not (3 <= c <= 5):
            return False
        return (7 <= r <= 9) if side == RED else (0 <= r <= 2)

    def on_own_side(self, r, side):
        return r >= 5 if side == RED else r <= 4

    # ---------- 走子 / 撤销 ----------
    def make_move(self, m):
        p = self.grid[m.fr][m.fc]
        cap = self.grid[m.tr][m.tc]
        self.history.append((m.fr, m.fc, m.tr, m.tc, p, cap))
        self.grid[m.tr][m.tc] = p
        self.grid[m.fr][m.fc] = '.'
        self.side = -self.side

    def undo_move(self):
        fr, fc, tr, tc, p, cap = self.history.pop()
        self.grid[fr][fc] = p
        self.grid[tr][tc] = cap
        self.side = -self.side

    # ---------- 走法生成 ----------
    def gen_piece_moves(self, r, c, pseudo=True):
        """生成 (r,c) 处棋子的走法列表(伪合法, 不含送将过滤)。"""
        p = self.grid[r][c]
        if p == '.':
            return []
        side = self.side_of(p)
        kind = p.lower()
        moves = []

        def add(tr, tc):
            if not self.in_board(tr, tc):
                return
            t = self.grid[tr][tc]
            if t == '.' or self.side_of(t) != side:
                moves.append(Move(r, c, tr, tc, t))

        if kind == 'k':
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                tr, tc = r + dr, c + dc
                if self.in_palace(tr, tc, side):
                    add(tr, tc)

        elif kind == 'a':
            for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                tr, tc = r + dr, c + dc
                if self.in_palace(tr, tc, side):
                    add(tr, tc)

        elif kind == 'b':
            for dr, dc in ((2, 2), (2, -2), (-2, 2), (-2, -2)):
                tr, tc = r + dr, c + dc
                if self.in_board(tr, tc) and self.on_own_side(tr, side) \
                        and self.grid[r + dr // 2][c + dc // 2] == '.':
                    add(tr, tc)

        elif kind == 'n':
            for dr, dc, br, bc in (
                (2, 1, 1, 0), (2, -1, 1, 0),
                (-2, 1, -1, 0), (-2, -1, -1, 0),
                (1, 2, 0, 1), (-1, 2, 0, 1),
                (1, -2, 0, -1), (-1, -2, 0, -1),
            ):
                lr, lc = r + br, c + bc
                if not self.in_board(lr, lc) or self.grid[lr][lc] != '.':
                    continue
                add(r + dr, c + dc)

        elif kind == 'r':
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                tr, tc = r + dr, c + dc
                while self.in_board(tr, tc):
                    t = self.grid[tr][tc]
                    if t == '.':
                        moves.append(Move(r, c, tr, tc))
                    else:
                        if self.side_of(t) != side:
                            moves.append(Move(r, c, tr, tc, t))
                        break
                    tr += dr
                    tc += dc

        elif kind == 'c':
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                tr, tc = r + dr, c + dc
                # 不吃: 走到空点
                while self.in_board(tr, tc) and self.grid[tr][tc] == '.':
                    moves.append(Move(r, c, tr, tc))
                    tr += dr
                    tc += dc
                # 翻炮架
                tr += dr
                tc += dc
                while self.in_board(tr, tc):
                    t = self.grid[tr][tc]
                    if t != '.':
                        if self.side_of(t) != side:
                            moves.append(Move(r, c, tr, tc, t))
                        break
                    tr += dr
                    tc += dc

        elif kind == 'p':
            fwd = 1 if side == BLACK else -1
            add(r + fwd, c)
            # 黑方向下过河(r>=5), 红方向上过河(r<=4)
            crossed = (r >= 5) if side == BLACK else (r <= 4)
            if crossed:
                add(r, c - 1)
                add(r, c + 1)

        return moves

    def gen_pseudo_moves(self):
        moves = []
        for r in range(HEIGHT):
            for c in range(WIDTH):
                p = self.grid[r][c]
                if p != '.' and self.side_of(p) == self.side:
                    moves.extend(self.gen_piece_moves(r, c))
        return moves

    def gen_legal_moves(self):
        result = []
        for m in self.gen_pseudo_moves():
            self.make_move(m)
            if not self.in_check(-self.side):
                result.append(m)
            self.undo_move()
        return result

    # ---------- 将军判定 ----------
    def kings_facing(self):
        rk = self.find_king(RED)
        bk = self.find_king(BLACK)
        if rk is None or bk is None:
            return False
        if rk[1] != bk[1]:
            return False
        c = rk[1]
        for r in range(bk[0] + 1, rk[0]):
            if self.grid[r][c] != '.':
                return False
        return True

    def is_attacked(self, r, c, by_side):
        """(r,c) 是否被 by_side 攻击。"""
        # 1. 对方将帅(白脸将)
        k = 'K' if by_side == RED else 'k'
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            tr, tc = r + dr, c + dc
            if self.in_board(tr, tc) and self.grid[tr][tc] == k:
                return True
        rk = self.find_king(by_side)
        if rk and rk[1] == c:
            blocked = False
            lo, hi = sorted((rk[0], r))
            for rr in range(lo + 1, hi):
                if self.grid[rr][c] != '.':
                    blocked = True
                    break
            if not blocked:
                return True

        # 2. 车 / 炮
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            tr, tc = r + dr, c + dc
            while self.in_board(tr, tc) and self.grid[tr][tc] == '.':
                tr += dr
                tc += dc
            if self.in_board(tr, tc):
                t = self.grid[tr][tc]
                if self.side_of(t) == by_side and t.lower() == 'r':
                    return True
                # 炮: 再翻一个炮架
                tr += dr
                tc += dc
                while self.in_board(tr, tc) and self.grid[tr][tc] == '.':
                    tr += dr
                    tc += dc
                if self.in_board(tr, tc):
                    t = self.grid[tr][tc]
                    if self.side_of(t) == by_side and t.lower() == 'c':
                        return True

        # 3. 马
        n = 'N' if by_side == RED else 'n'
        for dr, dc, br, bc in (
            (2, 1, 1, 0), (2, -1, 1, 0),
            (-2, 1, -1, 0), (-2, -1, -1, 0),
            (1, 2, 0, 1), (-1, 2, 0, 1),
            (1, -2, 0, -1), (-1, -2, 0, -1),
        ):
            sr, sc = r + dr, c + dc
            if self.in_board(sr, sc) and self.grid[sr][sc] == n:
                lr, lc = r + br, c + bc
                if self.in_board(lr, lc) and self.grid[lr][lc] == '.':
                    return True

        # 4. 兵卒: 兵向前攻击(无需过河), 过河后可横向攻击
        if by_side == RED:  # 红兵向上走(row减小)
            pr = r + 1
            if 0 <= pr < HEIGHT and self.grid[pr][c] == 'P':
                return True
            if r <= 4:  # 与目标同行的红兵已过河, 可横咬
                for pc in (c - 1, c + 1):
                    if 0 <= pc < WIDTH and self.grid[r][pc] == 'P':
                        return True
        else:
            pr = r - 1
            if 0 <= pr < HEIGHT and self.grid[pr][c] == 'p':
                return True
            if r >= 5:
                for pc in (c - 1, c + 1):
                    if 0 <= pc < WIDTH and self.grid[r][pc] == 'p':
                        return True

        return False

    def in_check(self, side=None):
        if side is None:
            side = self.side
        kp = self.find_king(side)
        if kp is None:
            return True
        return self.is_attacked(kp[0], kp[1], -side) or self.kings_facing()

    # ---------- 终局 ----------
    def game_status(self):
        """返回 'red_win' / 'black_win' / None(进行中)。调用时按当前走子方判断。"""
        legal = self.gen_legal_moves()
        if legal:
            return None
        return 'red_win' if self.side == BLACK else 'black_win'
