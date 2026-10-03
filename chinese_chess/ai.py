# -*- coding: utf-8 -*-
"""
象棋AI: Negamax + Alpha-Beta剪枝 + 迭代加深 + Zobrist置换表
        + MVV-LVA走法排序 + 静态搜索 + 难度分级
返回的分值约定: 相对当前走子方(negamax), 正数表示当前方优势。
将杀分 MATE; 搜索到被将杀时返回 -(MATE - ply)。
"""

import random
import time

from board import RED, BLACK, Board, Move
from evaluate import evaluate, PIECE_VALUE

MATE = 30000
MATE_THRESHOLD = 29000
INF = 10 ** 9

# 难度配置: (最大搜索深度, 思考毫秒, 随机性: None或0~1 随机走弱的概率)
LEVELS = {
    'easy': {'depth': 1, 'time_ms': 500, 'blunder': 0.35, 'random_cut': 120},
    'normal': {'depth': 3, 'time_ms': 1500, 'blunder': 0.0, 'random_cut': 0},
    'hard': {'depth': 5, 'time_ms': 4000, 'blunder': 0.0, 'random_cut': 0},
}


# ---------------- Zobrist ----------------
_rng = random.Random(20260923)


def _rand64():
    return _rng.getrandbits(64)


ZOBRIST_PIECE = {}
for r in range(10):
    for c in range(9):
        for p in 'KABNRCPkabnrcp':
            ZOBRIST_PIECE[(r, c, p)] = _rand64()
ZOBRIST_SIDE = _rand64()


def board_hash(board):
    h = 0
    for r in range(10):
        for c in range(9):
            p = board.grid[r][c]
            if p != '.':
                h ^= ZOBRIST_PIECE[(r, c, p)]
    if board.side == RED:
        h ^= ZOBRIST_SIDE
    return h


# ---------------- AI ----------------
class ChessAI:
    def __init__(self, level='normal'):
        self.set_level(level)
        self.tt = {}
        self.nodes = 0
        self.start_time = 0.0
        self.time_limit = 1.0
        self.stop = False
        self.hashv = 0
        self.repeat_map = {}
        self.null_move_ok = True
        self._in_iid = False
        self._reset_search_tables()

    def set_level(self, level):
        cfg = LEVELS[level]
        self.level = level
        self.max_depth = cfg['depth']
        self.time_ms = cfg['time_ms']
        self.blunder = cfg['blunder']
        self.random_cut = cfg['random_cut']

    def _reset_search_tables(self):
        # 杀手走法: 每层两个槽; 历史启发: 起点/终点 -> 权重
        self.killers = {}          # ply -> [Move, Move]
        self.history = {}          # (fr,fc,tr,tc) -> int

    # ---------- 置换表分值处理 ----------
    @staticmethod
    def _score_to_tt(score, ply):
        if score > MATE_THRESHOLD:
            return score + ply
        if score < -MATE_THRESHOLD:
            return score - ply
        return score

    @staticmethod
    def _score_from_tt(score, ply):
        if score > MATE_THRESHOLD:
            return score - ply
        if score < -MATE_THRESHOLD:
            return score + ply
        return score

    # ---------- 走法排序 ----------
    @staticmethod
    def _same_move(a, b):
        return a is not None and b is not None and \
            a.fr == b.fr and a.fc == b.fc and a.tr == b.tr and a.tc == b.tc

    def order_moves(self, board, moves, tt_move, ply=0):
        killer_slots = self.killers.get(ply, [])

        def key(m):
            s = 0
            if self._same_move(m, tt_move):
                s += 10_000_000
            if m.captured != '.':
                victim = PIECE_VALUE[m.captured.upper()]
                attacker = PIECE_VALUE[board.grid[m.fr][m.fc].upper()]
                s += 1_000_000 + victim * 10 - attacker  # MVV-LVA
            else:
                if self._same_move(m, killer_slots[0] if len(killer_slots) > 0 else None):
                    s += 900_000
                elif self._same_move(m, killer_slots[1] if len(killer_slots) > 1 else None):
                    s += 800_000
                s += self.history.get(
                    (m.fr, m.fc, m.tr, m.tc), 0)
            return s
        moves.sort(key=key, reverse=True)
        return moves

    # ---------- 杀手 / 历史 更新(在产生 beta 剪枝时调用) ----------
    def _record_cutoff(self, m, ply, depth):
        slots = self.killers.setdefault(ply, [])
        if not any(self._same_move(m, k) for k in slots):
            slots.insert(0, m)
            if len(slots) > 2:
                slots.pop()
        self.history[(m.fr, m.fc, m.tr, m.tc)] = \
            self.history.get((m.fr, m.fc, m.tr, m.tc), 0) + depth * depth

    # ---------- 大子检测(空着裁剪前提, 避免残局误判) ----------
    def _has_major_material(self, board):
        for r in range(10):
            for c in range(9):
                p = board.grid[r][c]
                if p != '.' and Board.side_of(p) == board.side \
                        and p.lower() in ('r', 'c', 'n'):
                    return True
        return False

    # ---------- 增量Zobrist ----------
    def _hash_update(self, board, m, is_make):
        """make_move 之后 / undo_move 之后各调用一次, 同步 hashv。"""
        p = board.grid[m.tr][m.tc] if is_make else board.grid[m.fr][m.fc]
        if is_make:
            # 起点棋子消失
            self.hashv ^= ZOBRIST_PIECE[(m.fr, m.fc, p)]
            # 被吃子从终点消失
            if m.captured != '.':
                self.hashv ^= ZOBRIST_PIECE[(m.tr, m.tc, m.captured)]
            # 棋子出现在终点
            self.hashv ^= ZOBRIST_PIECE[(m.tr, m.tc, p)]
        else:
            p2 = board.grid[m.fr][m.fc]
            self.hashv ^= ZOBRIST_PIECE[(m.tr, m.tc, p2)]
            self.hashv ^= ZOBRIST_PIECE[(m.fr, m.fc, p2)]
            if m.captured != '.':
                self.hashv ^= ZOBRIST_PIECE[(m.tr, m.tc, m.captured)]
        self.hashv ^= ZOBRIST_SIDE

    # ---------- 静态搜索 ----------
    def quiescence(self, board, alpha, beta, ply, depth_left=6):
        self.nodes += 1
        if (self.nodes & 2047) == 0:
            if time.perf_counter() - self.start_time > self.time_limit:
                self.stop = True

        stand = evaluate(board) * board.side
        in_check = board.in_check()

        # 被将军时：不能只看静态分（可能正在被将杀），需生成全部合法应将
        if not in_check:
            if stand >= beta:
                return beta
            if stand > alpha:
                alpha = stand
            if depth_left <= 0:
                return alpha

        if in_check:
            # 将军将脱：只考虑合法走法，且不做静态分截断
            pseudo = board.gen_pseudo_moves()
            moves = []
            for m in pseudo:
                board.make_move(m)
                self._hash_update(board, m, True)
                if board.in_check(-board.side):
                    board.undo_move()
                    self._hash_update(board, m, False)
                    continue
                moves.append(m)
                board.undo_move()
                self._hash_update(board, m, False)
            if not moves:
                return -(MATE - ply)  # 将杀
            self.order_moves(board, moves, None)
        else:
            moves = [m for m in board.gen_pseudo_moves() if m.captured != '.']
            self.order_moves(board, moves, None)

        for m in moves:
            board.make_move(m)
            self._hash_update(board, m, True)
            if board.in_check(-board.side):
                board.undo_move()
                self._hash_update(board, m, False)
                continue
            score = -self.quiescence(board, -beta, -alpha, ply + 1, depth_left - 1)
            board.undo_move()
            self._hash_update(board, m, False)
            if self.stop:
                return alpha
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    # ---------- 主搜索 ----------
    def negamax(self, board, depth, alpha, beta, ply):
        self.nodes += 1
        if (self.nodes & 2047) == 0:
            if time.perf_counter() - self.start_time > self.time_limit:
                self.stop = True

        alpha_orig = alpha
        tt_entry = self.tt.get(self.hashv)
        tt_move = None
        if tt_entry is not None:
            t_depth, t_flag, t_score, t_move = tt_entry
            if t_depth >= depth:
                t_score = self._score_from_tt(t_score, ply)
                if t_flag == 0:       # exact
                    return t_score
                elif t_flag == 1:     # lower bound
                    if t_score > alpha:
                        alpha = t_score
                elif t_flag == 2:     # upper bound
                    if t_score < beta:
                        beta = t_score
                if alpha >= beta:
                    return t_score
            tt_move = t_move

        if depth <= 0:
            return self.quiescence(board, alpha, beta, ply)

        moves = [m for m in board.gen_pseudo_moves()]
        if not moves:
            # 无子可动: 将杀或困毙, 中国象棋均判负
            return -(MATE - ply)

        # 被将军：检查延伸，多搜一层，战术不被深度截断
        giving_check = board.in_check()
        if giving_check and depth > 1:
            depth += 1

        # ---- 空着裁剪: 非将军局面, 让对手一步仍占优则剪枝 ----
        # 条件: 深度足够、当前不在被将军、残局不启用(避免无可用子力时误判)
        if self.null_move_ok and depth >= 3 and not giving_check \
                and self._has_major_material(board) and ply > 0:
            board.side = -board.side
            self.hashv ^= ZOBRIST_SIDE
            R = 2
            score = -self.negamax(board, depth - 1 - R, -beta, -beta + 1, ply + 1)
            board.side = -board.side
            self.hashv ^= ZOBRIST_SIDE
            if self.stop:
                return score
            if score >= beta:
                return beta

        # ---- 内部迭代加深(IID): 无 tt_move 时浅搜获取首走法 ----
        if (tt_move is None and depth >= 3
                and not getattr(self, '_in_iid', False)):
            self._in_iid = True
            iid_depth = depth - 2
            iid_alpha = max(alpha, -MATE + 100)
            iid_beta = min(beta, MATE - 100)
            # 用 MVV-LVA 粗排后只搜前 8 个走法, 控制开销
            iid_moves = list(moves)
            iid_moves.sort(
                key=lambda m: (1_000_000 if m.captured != '.' else 0)
                + (PIECE_VALUE.get(m.captured.upper(), 0) if m.captured != '.' else 0),
                reverse=True)
            iid_best_move = None
            iid_best_score = -INF
            for iid_m in iid_moves[:8]:
                board.make_move(iid_m)
                self._hash_update(board, iid_m, True)
                if board.in_check(-board.side):
                    board.undo_move()
                    self._hash_update(board, iid_m, False)
                    continue
                s = -self.negamax(board, iid_depth - 1,
                                  -iid_beta, -iid_alpha, ply + 1)
                board.undo_move()
                self._hash_update(board, iid_m, False)
                if self.stop:
                    break
                if s > iid_best_score:
                    iid_best_score = s
                    iid_best_move = iid_m
                if s > iid_alpha:
                    iid_alpha = s
            self._in_iid = False
            if iid_best_move is not None:
                tt_move = iid_best_move
            if self.stop:
                return iid_best_score if iid_best_score > -INF else alpha

        moves = self.order_moves(board, moves, tt_move, ply)

        legal = 0
        best_score = -INF
        best_move = None
        first = True
        move_index = 0
        for m in moves:
            board.make_move(m)
            self._hash_update(board, m, True)
            if board.in_check(-board.side):
                board.undo_move()
                self._hash_update(board, m, False)
                continue
            legal += 1

            # ---- LMR 后期着法缩减 ----
            # 对排在后面的安静走法(非吃子、非将军、非置换表走法)少搜一层,
            # 把算力集中到主线; 缩减后若 fail-high 会在下方用原深度 re-search
            extension = 0
            if (getattr(self, 'lmr_enabled', True) and not first
                    and self.null_move_ok and depth >= 3
                    and not giving_check and m.captured == '.'
                    and move_index >= 3):
                # 走这步后是否给对方将军, 将军则不缩减
                if not board.in_check():
                    extension = -1

            search_depth = depth - 1 + extension
            if first or not self.null_move_ok:
                # 主变量走法：全窗口搜索
                score = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
            else:
                # PVS：先用零窗口快速探测(缩减后的深度)
                score = -self.negamax(board, search_depth,
                                      -(alpha + 1), -alpha, ply + 1)
                if score > alpha and score < beta and not self.stop:
                    # 失败：重新用正常深度全窗口搜索
                    score = -self.negamax(board, depth - 1,
                                          -beta, -alpha, ply + 1)
            first = False
            move_index += 1
            board.undo_move()
            self._hash_update(board, m, False)
            if self.stop:
                return best_score if best_score > -INF else alpha
            if score > best_score:
                best_score = score
                best_move = m
            if score > alpha:
                alpha = score
            if alpha >= beta:
                # 记录杀手走法(仅安静走法)与历史启发
                if m.captured == '.':
                    self._record_cutoff(m, ply, depth)
                break

        if legal == 0:
            return -(MATE - ply)

        # 置换表存储
        if best_score <= alpha_orig:
            flag = 2
        elif best_score >= beta:
            flag = 1
        else:
            flag = 0
        self.tt[self.hashv] = (
            depth, flag, self._score_to_tt(best_score, ply), best_move)
        return best_score

    # ---------- 迭代加深入口 ----------
    def choose_move(self, board):
        self.tt = {}
        self.nodes = 0
        self.stop = False
        self.start_time = time.perf_counter()
        self.time_limit = self.time_ms / 1000.0
        self.hashv = board_hash(board)
        self._reset_search_tables()

        moves = board.gen_legal_moves()
        if not moves:
            return None
        if len(moves) == 1:
            return moves[0]

        # ---- 开局库查询: 命中则直接返回, 节省搜索 ----
        book = getattr(self, 'opening_book', None)
        if book:
            from opening_book import lookup_opening_book, uci_to_move
            uci = lookup_opening_book(board, book)
            if uci:
                m = uci_to_move(board, uci)
                if m:
                    self.last_depth = 0
                    self.last_score = 0
                    self.elapsed = 0
                    return m

        # 简单难度: 概率性走出"软手"
        if self.blunder > 0 and random.random() < self.blunder:
            return self._weak_move(board, moves)

        # 预计算所有根走法的"兑子奖励+防偷袭风险"(只算一次, 各层共享)
        self._root_risk = self._precompute_root_risk(board, moves)

        best_move = moves[0]
        for depth in range(1, self.max_depth + 1):
            alpha, beta = -INF, INF
            cur_best = None
            cur_score = -INF
            ordered = self.order_moves(board, moves, best_move)
            for m in ordered:
                board.make_move(m)
                self._hash_update(board, m, True)
                score = -self.negamax(board, depth - 1, -beta, -alpha, 1)

                # ---- 领先兑子简化 + 防偷袭微调(查表, 不重复计算) ----
                if not self.stop:
                    score += self._root_risk.get(
                        (m.fr, m.fc, m.tr, m.tc), 0)

                board.undo_move()
                self._hash_update(board, m, False)
                if self.stop:
                    break
                if score > cur_score:
                    cur_score = score
                    cur_best = m
                if score > alpha:
                    alpha = score
            if not self.stop and cur_best is not None:
                best_move = cur_best
                self.last_depth = depth
                self.last_score = cur_score
            if self.stop:
                break
            if abs(cur_score) > MATE_THRESHOLD:
                break

        self.elapsed = time.perf_counter() - self.start_time
        return best_move

    # ---------- 预计算根走法风险/简化(每步只跑一次) ----------
    def _precompute_root_risk(self, root_board, moves):
        """对每个根走法计算'领先兑子奖励 - 偷袭风险', 返回坐标->修正分。"""
        result = {}
        for m in moves:
            root_board.make_move(m)
            self._hash_update(root_board, m, True)
            if root_board.in_check(-root_board.side):
                # 送将非法, 不会被选; 无需计算
                root_board.undo_move()
                self._hash_update(root_board, m, False)
                continue
            adjust = self._root_adjust(root_board, m)
            result[(m.fr, m.fc, m.tr, m.tc)] = adjust
            root_board.undo_move()
            self._hash_update(root_board, m, False)
        return result

    # ---------- 根节点走法微调: 领先兑子简化 + 防偷袭 ----------
    def _root_adjust(self, board_after, m):
        """在根节点(我方走完 m 后)对走法做风险/简化微调。返回分值修正。
        此时 board_after.side 为对手, 评估需从我方(=-side)视角。"""
        adjust = 0

        # 我方子力分(正=我方领先)
        my_material = evaluate(board_after) * (-board_after.side)

        # 1) 领先时主动兑大子: 吃掉对方车马炮且我方明显领先 -> 奖励
        if m.captured != '.' and m.captured.lower() in ('r', 'n', 'c'):
            if my_material > 200:
                cap_val = PIECE_VALUE[m.captured.upper()]
                # 领先越多、兑掉的子越大, 越鼓励
                adjust += min(60, cap_val // 30 + my_material // 100)

        # 2) 防偷袭检测: 我方走完后, 对手是否有立刻强吃大子或将军的走法
        #    用一层浅层检测暴露在对手火力下的风险(地平线外威胁)
        risk = 0
        check_risk = 0
        opp_moves = board_after.gen_pseudo_moves()
        for om in opp_moves:
            if om.captured != '.' and om.captured.lower() in ('r', 'n', 'c'):
                # 对手能白吃我大子: 被吃子价值>=攻击子价值才算偷袭
                victim_val = PIECE_VALUE[om.captured.upper()]
                attacker_val = PIECE_VALUE[
                    board_after.grid[om.fr][om.fc].upper()]
                if victim_val >= attacker_val:
                    risk = max(risk, victim_val // 4)
            # 将军抽将风险: 只对非吃子安静走法检测(吃子已在上面覆盖),
            # 减少 make/in_check 次数
            elif check_risk < 50:
                board_after.make_move(om)
                self._hash_update(board_after, om, True)
                if board_after.in_check(-board_after.side):
                    check_risk = 50
                board_after.undo_move()
                self._hash_update(board_after, om, False)

        adjust -= max(risk, check_risk)
        return adjust

    # ---------- 弱棋: 选评分靠后的走法 ----------
    def _weak_move(self, board, moves):
        scored = []
        for m in moves:
            board.make_move(m)
            # 走完后评估(从走完方视角): 用 -side 视角取分
            s = evaluate(board) * (-board.side)
            board.undo_move()
            scored.append((s, m))
        scored.sort(key=lambda x: x[0])
        # 在后 40% 里随机
        tail = scored[: max(1, len(scored) * 4 // 10)]
        return random.choice(tail)[1]
