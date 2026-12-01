# -*- coding: utf-8 -*-
"""
中国象棋规则引擎
棋盘: 10行 x 9列。row=0 为黑方底线(上方), row=9 为红方底线(下方)。
棋子编码: 大写=红方(R, 人类), 小写=黑方(b, AI)
  K/k 将帅  A/a 仕士  B/b 相象  N/n 马  R/r 车  C/c 炮  P/p 兵卒
"""

import random

RED = 1
BLACK = -1

WIDTH = 9
HEIGHT = 10

INIT_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR r - - 0 1"

PIECE_CHARS = {
    'K': '帅', 'A': '仕', 'B': '相', 'N': '马', 'R': '车', 'C': '炮', 'P': '兵',
    'k': '将', 'a': '士', 'b': '象', 'n': '马', 'r': '车', 'c': '炮', 'p': '卒',
}

# ---------------- Zobrist 哈希 ----------------
# 从 ai.py 搬到这里, 因为 Board 现在自己增量维护局面哈希(重复局面判和需要)。
# 种子和生成顺序必须保持原样, 否则已经存下来的 model/opening_book.json
# 里所有以哈希为键的局面都会失效。
_ZOBRIST_RNG = random.Random(20260923)

# is_attacked 是搜索里最热的函数, 这两个表和维度常量预先算好,
# 避免每次调用都重新构造元组 / 取模块属性。
_H = HEIGHT
_W = WIDTH
_DIRS4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
_KNIGHT_ATK = ((2, 1, 1, 0), (2, -1, 1, 0),
               (-2, 1, -1, 0), (-2, -1, -1, 0),
               (1, 2, 0, 1), (-1, 2, 0, 1),
               (1, -2, 0, -1), (-1, -2, 0, -1))


def _rand64():
    return _ZOBRIST_RNG.getrandbits(64)


ZOBRIST_PIECE = {}
for _r in range(HEIGHT):
    for _c in range(WIDTH):
        for _p in 'KABNRCPkabnrcp':
            ZOBRIST_PIECE[(_r, _c, _p)] = _rand64()
ZOBRIST_SIDE = _rand64()


def board_hash(board):
    """全盘扫描计算 Zobrist(总是正确, 但比增量版慢)。
    搜索内部请用 board.zobrist / board_hash 之外的地方保持原语义。"""
    h = 0
    for r in range(HEIGHT):
        for c in range(WIDTH):
            p = board.grid[r][c]
            if p != '.':
                h ^= ZOBRIST_PIECE[(r, c, p)]
    if board.side == RED:
        h ^= ZOBRIST_SIDE
    return h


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
        # 局面哈希历史(含当前局面)与计数, 用于重复局面判和。
        # pos_history 随 make_move/undo_move 一起增减, 所以搜索递归时它天然
        # 同时记录了"实战历史"和"当前搜索路径", 不需要在搜索里另建数组。
        self.pos_history = []
        self._pos_counts = {}
        self.zobrist = 0
        self.king_pos = {RED: None, BLACK: None}
        self.load_fen(fen)

    # ---------- FEN ----------
    def load_fen(self, fen):
        # 先清空: 在已有的 Board 上重复调用 load_fen 时旧棋子必须消失,
        # 否则载入残局/自定义局面会把上一局的棋子留在棋盘上。
        self.grid = [['.' for _ in range(WIDTH)] for _ in range(HEIGHT)]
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
        # 局面换了, 历史和哈希都从头开始
        self.zobrist = board_hash(self)
        self.history = []
        self.pos_history = [self.zobrist]
        self._pos_counts = {self.zobrist: 1}
        # 王位缓存: 只在这里扫一次全盘
        self._refresh_king_pos()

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
        b.zobrist = self.zobrist
        b.pos_history = list(self.pos_history)
        b._pos_counts = dict(self._pos_counts)
        b.king_pos = dict(self.king_pos)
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
        # 王位是增量维护的(见 load_fen / make_move / undo_move)。
        # 为什么必须缓存: is_attacked / in_check / kings_facing 每次都要问王位,
        # 而 in_check 每节点被调用约 2.5 次、每次要问 3 回王位。原来每次都做一遍
        # 10x9=90 格的全盘扫描, 实测那一个函数就吃掉搜索 16% 的时间。
        return self.king_pos[side]

    def _scan_king(self, side):
        """全盘扫描找王。只在载入局面/异常兜底时用, 不要放进热路径。"""
        target = 'K' if side == RED else 'k'
        grid = self.grid
        for r in range(HEIGHT):
            row = grid[r]
            for c in range(WIDTH):
                if row[c] == target:
                    return (r, c)
        return None

    def _refresh_king_pos(self):
        self.king_pos = {RED: self._scan_king(RED),
                         BLACK: self._scan_king(BLACK)}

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
        # 增量维护 Zobrist
        self.zobrist ^= ZOBRIST_PIECE[(m.fr, m.fc, p)]
        if cap != '.':
            self.zobrist ^= ZOBRIST_PIECE[(m.tr, m.tc, cap)]
        self.zobrist ^= ZOBRIST_PIECE[(m.tr, m.tc, p)]
        self.grid[m.tr][m.tc] = p
        self.grid[m.fr][m.fc] = '.'
        # 增量维护王位缓存(只在这一个地方更新, 避免热路径上全盘扫描)
        if p == 'K':
            self.king_pos[RED] = (m.tr, m.tc)
        elif p == 'k':
            self.king_pos[BLACK] = (m.tr, m.tc)
        if cap == 'K':
            self.king_pos[RED] = None
        elif cap == 'k':
            self.king_pos[BLACK] = None
        self.side = -self.side
        self.zobrist ^= ZOBRIST_SIDE
        # 记录新局面(含搜索路径, 因为搜索也用 make_move/undo_move)
        self.pos_history.append(self.zobrist)
        self._pos_counts[self.zobrist] = \
            self._pos_counts.get(self.zobrist, 0) + 1

    def undo_move(self):
        fr, fc, tr, tc, p, cap = self.history.pop()
        # 先撤销局面记录
        h = self.pos_history.pop()
        n = self._pos_counts.get(h, 0) - 1
        if n > 0:
            self._pos_counts[h] = n
        else:
            self._pos_counts.pop(h, None)
        # 再撤销 Zobrist
        self.zobrist ^= ZOBRIST_PIECE[(tr, tc, p)]
        self.zobrist ^= ZOBRIST_PIECE[(fr, fc, p)]
        if cap != '.':
            self.zobrist ^= ZOBRIST_PIECE[(tr, tc, cap)]
        self.zobrist ^= ZOBRIST_SIDE
        self.grid[fr][fc] = p
        self.grid[tr][tc] = cap
        if p == 'K':
            self.king_pos[RED] = (fr, fc)
        elif p == 'k':
            self.king_pos[BLACK] = (fr, fc)
        if cap == 'K':
            self.king_pos[RED] = (tr, tc)
        elif cap == 'k':
            self.king_pos[BLACK] = (tr, tc)
        self.side = -self.side

    # ---------- 空着(供空着裁剪使用) ----------
    def make_null(self):
        """不做任何走子, 只交换走子方。不进入 pos_history —— 空着不是真实
        局面, 不应该参与重复局面判和。"""
        self.side = -self.side
        self.zobrist ^= ZOBRIST_SIDE

    def undo_null(self):
        self.side = -self.side
        self.zobrist ^= ZOBRIST_SIDE

    # ---------- 重复局面 ----------
    def position_repeats(self):
        """当前局面(含搜索路径)出现过几次, 至少为 1。
        2 表示"这个局面以前已经出现过一次"。"""
        return self._pos_counts.get(self.zobrist, 0)

    def is_draw(self):
        """中国象棋: 同一局面出现三次判和。"""
        return self.position_repeats() >= 3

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
        """(r,c) 是否被 by_side 攻击。

        这是整个搜索里最热的函数: in_check 每个节点被调用 6.1 次, 而 in_check
        基本就是它 —— 实测 is_attacked 占了搜索约一半的时间。所以这里刻意避开
        一切可避的开销: 不调 self.in_board / self.side_of, 不做 t.lower() 的
        字符串分配, 方向表和兵种字符全部预先算好, 棋盘取到局部变量。
        每个分支的判定逻辑与原实现逐条一致(见 tests 里的等价性校验)。
        """
        grid = self.grid
        if by_side == RED:
            k, rook, cannon, knight, pawn = 'K', 'R', 'C', 'N', 'P'
        else:
            k, rook, cannon, knight, pawn = 'k', 'r', 'c', 'n', 'p'

        # 1. 对方将帅贴身
        if r > 0 and grid[r - 1][c] == k:
            return True
        if r < _H - 1 and grid[r + 1][c] == k:
            return True
        if c > 0 and grid[r][c - 1] == k:
            return True
        if c < _W - 1 and grid[r][c + 1] == k:
            return True

        # 1b. 白脸将: 对方将帅同列且中间无子
        ek = self.king_pos[by_side]
        if ek is not None and ek[1] == c:
            er = ek[0]
            lo, hi = (er, r) if er < r else (r, er)
            blocked = False
            for rr in range(lo + 1, hi):
                if grid[rr][c] != '.':
                    blocked = True
                    break
            if not blocked:
                return True

        # 2. 车 / 炮
        for dr, dc in _DIRS4:
            tr = r + dr
            tc = c + dc
            while 0 <= tr < _H and 0 <= tc < _W and grid[tr][tc] == '.':
                tr += dr
                tc += dc
            if 0 <= tr < _H and 0 <= tc < _W:
                t = grid[tr][tc]
                if t == rook:
                    return True
                # 炮: 再翻一个炮架
                tr += dr
                tc += dc
                while 0 <= tr < _H and 0 <= tc < _W and grid[tr][tc] == '.':
                    tr += dr
                    tc += dc
                if 0 <= tr < _H and 0 <= tc < _W and grid[tr][tc] == cannon:
                    return True

        # 3. 马
        for dr, dc, br, bc in _KNIGHT_ATK:
            sr = r + dr
            sc = c + dc
            if 0 <= sr < _H and 0 <= sc < _W and grid[sr][sc] == knight:
                lr = r + br
                lc = c + bc
                if (0 <= lr < _H and 0 <= lc < _W
                        and grid[lr][lc] == '.'):
                    return True

        # 4. 兵卒: 兵向前攻击(无需过河), 过河后可横向攻击
        if by_side == RED:          # 红兵向上走(row 减小)
            pr = r + 1
            if pr < _H and grid[pr][c] == pawn:
                return True
            if r <= 4:              # 与目标同行的红兵已过河, 可横咬
                if c > 0 and grid[r][c - 1] == pawn:
                    return True
                if c < _W - 1 and grid[r][c + 1] == pawn:
                    return True
        else:
            pr = r - 1
            if pr >= 0 and grid[pr][c] == pawn:
                return True
            if r >= 5:
                if c > 0 and grid[r][c - 1] == pawn:
                    return True
                if c < _W - 1 and grid[r][c + 1] == pawn:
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
        """返回 'red_win' / 'black_win' / 'draw' / None(进行中)。
        调用时按当前走子方判断: 无子可动(将杀或困毙)在象棋里都判负。"""
        if self.is_draw():
            return 'draw'
        legal = self.gen_legal_moves()
        if legal:
            return None
        return 'red_win' if self.side == BLACK else 'black_win'
