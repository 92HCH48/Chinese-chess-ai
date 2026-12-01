# -*- coding: utf-8 -*-
"""
中国象棋人机对弈 GUI (tkinter, Python标准库, 无需安装任何依赖)
红方=人类(屏幕下方), 黑方=AI(屏幕上方)。
"""

import os
import queue
import threading
import tkinter as tk
from tkinter import messagebox

from board import Board, Move, RED, BLACK, PIECE_CHARS
from ai import ChessAI, MATE_THRESHOLD
from notation import move_notation
from player import make_player

# 经典残局库 (FEN 格式)
# 修正说明:
#  1. 原来的 "马擒单士" / "炮仕胜单士" 名字里有"单士", FEN 里却只有光将,
#     黑方一个士都没有; "车兵胜单士" 的红兵还被放在 (9,7) —— 红兵从第 6 行
#     往上走, 永远不可能出现在第 9 行, 是个不可达局面。
#  2. 前三个局面的红帅(9,4)与黑将(0,4)在 4 路照面且中间无子, 属于非法局面
#     (红方一开局就被"白脸将"将军)。下面把黑将挪到 3 路, 各自都合法。
ENDGAMES = {
    "单车胜光将": "3k5/9/9/9/9/9/9/9/9/4K1R2 r - - 0 1",
    "马擒单士": "3k1a3/9/9/9/9/9/9/9/9/4K1N2 r - - 0 1",
    "炮仕胜单士": "3k1a3/9/9/9/9/9/9/9/9/3AK1C2 r - - 0 1",
    "车兵胜单士": "3ak4/9/9/9/4P4/9/9/9/9/4K1R2 r - - 0 1",
}

# AI 线程出错时投递给主线程的哨兵, 避免界面永远停在"AI 思考中…"
AI_ERROR = '__AI_ERROR__'
# 非致命提示(例如未装 PyTorch 自动回退 CPU), 只更新状态栏, 不弹对话框
AI_NOTICE = '__AI_NOTICE__'

# ---------- 界面参数 ----------
CELL = 64
MARGIN = 40
BOARD_W = 8 * CELL + MARGIN * 2     # 692
BOARD_H = 9 * CELL + MARGIN * 2     # 656
SIDE_PANEL = 260
WIN_W = BOARD_W + SIDE_PANEL
WIN_H = BOARD_H + 20

COLOR_BG = "#f3d9a4"
COLOR_LINE = "#5b3a1a"
COLOR_RED = "#c62828"
COLOR_BLACK = "#212121"
COLOR_HINT = "#1b5e20"
COLOR_SEL = "#1565c0"
COLOR_LAST = "#f9a825"


def rc_to_xy(r, c):
    return MARGIN + c * CELL, MARGIN + r * CELL


def xy_to_rc(x, y):
    c = round((x - MARGIN) / CELL)
    r = round((y - MARGIN) / CELL)
    if 0 <= r <= 9 and 0 <= c <= 8:
        return r, c
    return None


class ChessApp:
    def __init__(self, root):
        self.root = root
        self.root.title("定盘星 CALIBER · 中国象棋人机对弈")
        self.root.resizable(False, False)

        self.board = Board()
        self.ai = ChessAI('normal')
        self.selected = None
        self.legal_targets = []
        self.last_move = None
        self.move_log = []          # [(red_text, black_text)]
        self.game_over = False
        self.ai_thinking = False
        self.result_q = queue.Queue()

        # 加载开局库
        try:
            from opening_book import load_opening_book
            self.opening_book = load_opening_book('model/opening_book.json')
        except Exception:
            self.opening_book = {}

        self._build_ui()
        self.canvas.bind("<Button-1>", self.on_click)
        self.root.after(120, self.poll_result)
        self.redraw()

    # ---------------- UI 搭建 ----------------
    def _build_ui(self):
        wrap = tk.Frame(self.root)
        wrap.pack()
        self.canvas = tk.Canvas(wrap, width=BOARD_W, height=BOARD_H,
                                bg=COLOR_BG, highlightthickness=0)
        self.canvas.pack(side=tk.LEFT)

        panel = tk.Frame(wrap, width=SIDE_PANEL, bg="#faf6ec")
        panel.pack(side=tk.LEFT, fill=tk.Y)
        panel.pack_propagate(False)

        tk.Label(panel, text="中国象棋", font=("微软雅黑", 22, "bold"),
                 bg="#faf6ec", fg="#5b3a1a").pack(pady=(18, 2))
        self.status_var = tk.StringVar(value="你执红先行")
        tk.Label(panel, textvariable=self.status_var, font=("微软雅黑", 11),
                 bg="#faf6ec", fg="#444").pack(pady=(0, 12))

        # 难度
        diff_box = tk.LabelFrame(panel, text="难度", bg="#faf6ec",
                                 font=("微软雅黑", 10))
        diff_box.pack(padx=16, fill=tk.X)
        self.level_var = tk.StringVar(value="normal")
        for val, text in (("easy", "入门"), ("normal", "进阶"),
                          ("hard", "大师")):
            tk.Radiobutton(diff_box, text=text, value=val,
                           variable=self.level_var, bg="#faf6ec",
                           command=self.on_level_change,
                           font=("微软雅黑", 10)).pack(anchor=tk.W, padx=10)

        # AI 模式
        mode_box = tk.LabelFrame(panel, text="AI 模式", bg="#faf6ec",
                                 font=("微软雅黑", 10))
        mode_box.pack(padx=16, pady=(10, 0), fill=tk.X)
        self.mode_var = tk.StringVar(value="search")
        for val, text in (("search", "纯搜索"), ("net", "纯神经网络"),
                          ("hybrid", "混合智能"),
                          ("gpu_hybrid", "GPU混合智能(需N卡)")):
            tk.Radiobutton(mode_box, text=text, value=val,
                           variable=self.mode_var, bg="#faf6ec",
                           font=("微软雅黑", 10)).pack(anchor=tk.W, padx=10)

        # 按钮
        btns = tk.Frame(panel, bg="#faf6ec")
        btns.pack(pady=14, padx=16, fill=tk.X)
        tk.Button(btns, text="新 局", command=self.new_game,
                  font=("微软雅黑", 11), height=2).pack(fill=tk.X, pady=3)
        tk.Button(btns, text="悔 棋", command=self.undo,
                  font=("微软雅黑", 11), height=2).pack(fill=tk.X, pady=3)
        tk.Button(btns, text="残局学习", command=self.on_endgame,
                  font=("微软雅黑", 11), height=2).pack(fill=tk.X, pady=3)

        # AI 信息
        self.info_var = tk.StringVar(value="")
        self.last_ai_score = 0
        tk.Label(panel, textvariable=self.info_var, bg="#faf6ec",
                 fg="#777", font=("微软雅黑", 9), justify=tk.LEFT
                 ).pack(padx=16, anchor=tk.W)
        # 实时胜率
        self.winrate_var = tk.StringVar(value="")
        tk.Label(panel, textvariable=self.winrate_var, bg="#faf6ec",
                 fg="#c62828", font=("微软雅黑", 12, "bold")
                 ).pack(padx=16, pady=(2, 0), anchor=tk.W)

        # 棋谱
        log_box = tk.LabelFrame(panel, text="棋谱", bg="#faf6ec",
                                font=("微软雅黑", 10))
        log_box.pack(padx=16, pady=(10, 16), fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(log_box, width=20, height=12,
                                font=("Consolas", 10), bg="#fffdf6",
                                relief=tk.FLAT, wrap=tk.NONE)
        sb = tk.Scrollbar(log_box, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # ---------------- 绘制 ----------------
    def redraw(self):
        cv = self.canvas
        cv.delete("all")
        # 横线
        for r in range(10):
            x0, y0 = rc_to_xy(r, 0)
            x1, y1 = rc_to_xy(r, 8)
            cv.create_line(x0, y0, x1, y1, fill=COLOR_LINE)
        # 竖线(中间河界断开)
        for c in range(9):
            x, y0 = rc_to_xy(0, c)
            _, y_top = rc_to_xy(4, c)
            _, y_bot = rc_to_xy(5, c)
            _, y9 = rc_to_xy(9, c)
            if c in (0, 8):
                cv.create_line(x, y0, x, y9, fill=COLOR_LINE)
            else:
                cv.create_line(x, y0, x, y_top, fill=COLOR_LINE)
                cv.create_line(x, y_bot, x, y9, fill=COLOR_LINE)

        # 九宫斜线
        x0, y0 = rc_to_xy(0, 3)
        x1, y1 = rc_to_xy(2, 5)
        cv.create_line(x0, y0, x1, y1, fill=COLOR_LINE)
        cv.create_line(*rc_to_xy(0, 5), *rc_to_xy(2, 3), fill=COLOR_LINE)
        cv.create_line(*rc_to_xy(7, 3), *rc_to_xy(9, 5), fill=COLOR_LINE)
        cv.create_line(*rc_to_xy(7, 5), *rc_to_xy(9, 3), fill=COLOR_LINE)

        # 河界文字
        cv.create_text(MARGIN + 2 * CELL, MARGIN + 4.5 * CELL,
                       text="楚 河", font=("宋体", 22), fill=COLOR_LINE)
        cv.create_text(MARGIN + 6 * CELL, MARGIN + 4.5 * CELL,
                       text="漢 界", font=("宋体", 22), fill=COLOR_LINE)

        # 上一步标记
        if self.last_move:
            for (r, c) in ((self.last_move.fr, self.last_move.fc),
                           (self.last_move.tr, self.last_move.tc)):
                x, y = rc_to_xy(r, c)
                cv.create_rectangle(x - 27, y - 27, x + 27, y + 27,
                                    outline=COLOR_LAST, width=3)

        # 选中与可走点
        if self.selected:
            r, c = self.selected
            x, y = rc_to_xy(r, c)
            cv.create_rectangle(x - 28, y - 28, x + 28, y + 28,
                                outline=COLOR_SEL, width=3)
        for (r, c) in self.legal_targets:
            x, y = rc_to_xy(r, c)
            if self.board.grid[r][c] == '.':
                cv.create_oval(x - 8, y - 8, x + 8, y + 8,
                               fill=COLOR_HINT, outline="")
            else:
                cv.create_oval(x - 28, y - 28, x + 28, y + 28,
                               outline=COLOR_HINT, width=3)

        # 棋子
        for r in range(10):
            for c in range(9):
                p = self.board.grid[r][c]
                if p == '.':
                    continue
                x, y = rc_to_xy(r, c)
                is_red = p.isupper()
                fill = "#fdecea" if is_red else "#f1f1f1"
                ring = COLOR_RED if is_red else COLOR_BLACK
                cv.create_oval(x - 27, y - 27, x + 27, y + 27,
                               fill=fill, outline=ring, width=2)
                cv.create_text(x, y, text=PIECE_CHARS[p],
                               font=("楷体", 26, "bold"),
                               fill=ring)

    # ---------------- 玩家点击 ----------------
    def on_click(self, event):
        if self.game_over or self.ai_thinking:
            return
        if self.board.side != RED:
            return
        rc = xy_to_rc(event.x, event.y)
        if rc is None:
            return
        r, c = rc
        p = self.board.grid[r][c]

        if self.selected is not None and (r, c) in self.legal_targets:
            m = self._find_move(self.selected[0], self.selected[1], r, c)
            self._do_human_move(m)
            return

        if p != '.' and Board.side_of(p) == RED:
            self.selected = (r, c)
            legal = self.board.gen_legal_moves()
            self.legal_targets = [(m.tr, m.tc) for m in legal
                                  if m.fr == r and m.fc == c]
        else:
            self.selected = None
            self.legal_targets = []
        self.redraw()

    def _find_move(self, fr, fc, tr, tc):
        for m in self.board.gen_legal_moves():
            if m.fr == fr and m.fc == fc and m.tr == tr and m.tc == tc:
                return m
        return None

    # ---------------- 走子流程 ----------------
    def _do_human_move(self, m):
        text = move_notation(self.board, m)
        self.board.make_move(m)
        self._pending_red = text
        self.selected = None
        self.legal_targets = []
        self.last_move = m
        self.redraw()

        if self._check_end():
            return
        self._start_ai()

    def _start_ai(self):
        self.ai_thinking = True
        self.status_var.set("AI 思考中…")
        self.info_var.set("")
        t = threading.Thread(target=self._ai_worker, daemon=True)
        t.start()

    def _ai_worker(self):
        # 整个工作线程必须兜住异常: 以前任何一步抛错(比如没装 torch 时选 GPU
        # 模式)都会让线程静默死掉, result_q 永远收不到东西, ai_thinking 一直是
        # True, 界面就永久卡在"AI 思考中…", 之后点任何按钮都被挡回去。
        try:
            self._ai_worker_inner()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.result_q.put((AI_ERROR, f"{type(exc).__name__}: {exc}",
                               0, 0, 0.0))

    def _ai_worker_inner(self):
        bcopy = self.board.copy()
        mode = self.mode_var.get()
        level = self.level_var.get()

        # CPU 模式：不使用 PyTorch，纯 numpy
        if mode == 'net':
            player = make_player({'mode': 'net'})
            player.opening_book = getattr(self, 'opening_book', {})
            move = player.choose_move(bcopy)
            self.result_q.put((move, '-', 0, 0, 0.0))
        elif mode == 'hybrid':
            # 混合智能：网络排序 + 深搜；三档棋力梯度
            hy_cfg = {
                'easy': {'max_depth': 4, 'time_ms': 3000},
                'normal': {'max_depth': 6, 'time_ms': 20000},
                'hard':   {'max_depth': 8, 'time_ms': 120000},
            }[level]
            player = make_player({'mode': 'hybrid', 'level': level,
                                  'max_depth': hy_cfg['max_depth'],
                                  'time_ms': hy_cfg['time_ms'],
                                  'blend': 0.0})
            player.opening_book = getattr(self, 'opening_book', {})
            move = player.choose_move(bcopy)
            self.result_q.put((move, getattr(player, 'last_depth', '-'),
                               getattr(player, 'last_score', 0),
                               getattr(player, 'nodes', 0),
                               getattr(player, 'elapsed', 0.0)))
        elif mode == 'gpu_hybrid':
            # GPU混合：CUDA策略网络 + 深搜；三档棋力梯度(无N卡自动回退CPU)
            gh_cfg = {
                # (深度, 思考ms, 网络权重): 入门少看步、降低网络指导
                'easy': {'max_depth': 3, 'time_ms': 2000,
                         'policy_weight': 200.0},
                'normal': {'max_depth': 6, 'time_ms': 10000,
                           'policy_weight': 400.0},
                'hard':   {'max_depth': 8, 'time_ms': 20000,
                           'policy_weight': 400.0},
            }[level]
            try:
                from gpu_player import GpuHybridAI
            except Exception as exc:
                # 没装 PyTorch 就退回 CPU 混合模式, 而不是让界面卡死。
                # 用非模态提示(只提示一次), 不要每步弹一次对话框。
                if not getattr(self, '_gpu_notice_shown', False):
                    self._gpu_notice_shown = True
                    self.result_q.put((AI_NOTICE,
                                       f"GPU 模式不可用({exc})，"
                                       f"已自动回退 CPU 混合模式", 0, 0, 0.0))
                player = make_player({'mode': 'hybrid', 'level': level,
                                      'max_depth': gh_cfg['max_depth'],
                                      'time_ms': gh_cfg['time_ms']})
            else:
                player = GpuHybridAI(
                    'model/weights.npz', level=level,
                    max_depth=gh_cfg['max_depth'],
                    time_ms=gh_cfg['time_ms'],
                    policy_weight=gh_cfg['policy_weight'])
            player.opening_book = getattr(self, 'opening_book', {})
            move = player.choose_move(bcopy)
            self.result_q.put((move, getattr(player, 'last_depth', '-'),
                               getattr(player, 'last_score', 0),
                               getattr(player, 'nodes', 0),
                               getattr(player, 'elapsed', 0.0)))
        else:
            # 纯搜索：大师档算5层，给足时间
            player = make_player({'mode': 'search', 'level': level,
                                  'time_ms': 2500 if level == 'hard' else 800})
            player.opening_book = getattr(self, 'opening_book', {})
            move = player.choose_move(bcopy)
            self.result_q.put((move, getattr(player, 'last_depth', '-'),
                               getattr(player, 'last_score', 0),
                               getattr(player, 'nodes', 0),
                               getattr(player, 'elapsed', 0.0)))

    def poll_result(self):
        try:
            while True:
                move, depth, score, nodes, elapsed = self.result_q.get_nowait()
                if move == AI_ERROR:
                    self._ai_failed(depth)
                    continue
                if move == AI_NOTICE:
                    self._ai_notice(depth)
                    continue
                # 单个结果处理失败不能把整个轮询打断: 否则 root.after 不再注册,
                # 之后所有 AI 结果都收不到, 界面又卡在"AI 思考中…"。
                try:
                    self._apply_ai_move(move, depth, score, nodes, elapsed)
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    self._ai_failed(
                        f"处理 AI 走法失败: {type(exc).__name__}: {exc}")
        except queue.Empty:
            pass
        finally:
            self.root.after(120, self.poll_result)

    def _ai_notice(self, message):
        """非致命提示: 只写到信息栏, 不打断用户。"""
        self.info_var.set(message)

    def _ai_failed(self, message):
        """AI 线程出错: 复位状态并把错误显示出来, 而不是静默卡死。"""
        self.ai_thinking = False
        self.status_var.set("AI 出错，请换一个模式或查看提示")
        self.info_var.set(message)
        # 对话框每次对局只弹一次, 避免连续报错时反复打断
        if not getattr(self, '_ai_error_shown', False):
            self._ai_error_shown = True
            try:
                messagebox.showerror("AI 出错", message)
            except Exception:
                pass

    def _apply_ai_move(self, move, depth, score, nodes, elapsed):
        self.ai_thinking = False
        self.last_ai_score = score  # 保存分数供胜率显示用
        if move is not None:
            # 局面可能已经变了(例如用户在 AI 思考期间点了"新局"/"悔棋"),
            # 此时过期的走法必须丢弃, 否则会在新棋盘上走出非法着法。
            legal = {(m.fr, m.fc, m.tr, m.tc)
                     for m in self.board.gen_legal_moves()}
            if (move.fr, move.fc, move.tr, move.tc) not in legal:
                return
        if move is None:
            self._end_game("red_win")
            return
        text = move_notation(self.board, move)
        self.board.make_move(move)
        self.last_move = move
        # 记录本回合
        red_t = getattr(self, '_pending_red', '')
        self.move_log.append((red_t, text))
        self._append_log(len(self.move_log), red_t, text)
        self.info_var.set(self._format_info(depth, nodes, elapsed))
        self.redraw()
        if not self._check_end():
            self._set_turn_status()

    def _score_to_winrate(self, score):
        """AI(黑方)视角分值 -> 黑方胜率(0~1), 用 sigmoid 映射。
        注意: ai.choose_move 返回的分数是"当前走子方"视角, 而 AI 永远执黑,
        所以这里是黑方胜率, 红方胜率要取 1 - 它。"""
        import math
        x = max(-10.0, min(10.0, score / 1000.0))
        return 1.0 / (1.0 + math.exp(-x))

    def _format_info(self, depth, nodes, elapsed):
        # 胜率显示
        score = getattr(self, 'last_ai_score', None)
        # 用 MATE_THRESHOLD 而不是写死的 30000: 否则将杀分(29000~30000)会被
        # 当成普通分数显示成 100%/0% 的"胜率"。
        if score is not None and abs(score) < MATE_THRESHOLD:
            ai_wr = self._score_to_winrate(score)   # AI 执黑
            self.winrate_var.set("红方胜率: %.1f%%" % ((1.0 - ai_wr) * 100))
        else:
            self.winrate_var.set("")
        mode = self.mode_var.get()
        name = {'search': '纯搜索', 'net': '纯神经网络',
                'hybrid': '混合智能',
                'gpu_hybrid': 'GPU混合智能'}[mode]
        if mode == 'net':
            return f"模式 {name}\n用时 {elapsed:.2f}s"
        return (f"模式 {name}\n搜索深度 {depth} 层\n节点 {nodes:,}\n"
                f"用时 {elapsed:.2f}s")

    # ---------------- 终局 ----------------
    def _check_end(self):
        """走完一步后检查终局: 三次重复判和, 或一方无子可动(将杀/困毙判负)。"""
        if self.board.is_draw():
            self._end_game('draw')
            return True
        if not self.board.gen_legal_moves():
            winner = 'red_win' if self.board.side == BLACK else 'black_win'
            self._end_game(winner)
            return True
        if self.board.in_check():
            who = "黑方" if self.board.side == BLACK else "红方"
            self.status_var.set(f"{who}被将军！")
        return False

    def _set_turn_status(self):
        """轮到人类走子时的状态栏。被将军必须留得住 —— 之前 _check_end 写好的
        "被将军！" 会被紧接着的 "轮到你了" 立刻覆盖掉, 玩家永远看不到。"""
        if self.board.in_check():
            who = "黑方" if self.board.side == BLACK else "红方"
            self.status_var.set(f"{who}被将军！轮到你了")
        else:
            self.status_var.set("轮到你了")

    def _end_game(self, winner):
        self.game_over = True
        self.ai_thinking = False
        if winner == 'draw':
            self.status_var.set("和棋（同一局面出现三次）")
            messagebox.showinfo("对局结束", "和棋：同一局面出现了三次。")
        elif winner == 'red_win':
            self.status_var.set("红方胜！🎉")
            messagebox.showinfo("对局结束", "恭喜，你赢了！")
        else:
            self.status_var.set("黑方胜")
            messagebox.showinfo("对局结束", "AI 获胜，再来一局吧～")
            self._save_review()
        self.redraw()

    def _save_review(self):
        """AI 获胜时生成复盘文件"""
        import os
        from datetime import datetime
        # 生成棋谱文本
        lines = ["对局复盘 - AI 获胜", "=" * 40]
        lines.append("时间：" + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        lines.append("难度：" + self.level_var.get())
        lines.append("模式：" + self.mode_var.get())
        lines.append("")
        lines.append("完整走法：")
        lines.append("-" * 40)
        for i, (red, black) in enumerate(self.move_log, 1):
            if red and black:
                lines.append(f"{i}. {red}  {black}")
            elif red:
                lines.append(f"{i}. {red}")
        lines.append("")
        lines.append("=" * 40)
        if self.move_log:
            total = len(self.move_log) * 2 if self.move_log[-1][1] \
                else len(self.move_log) * 2 - 1
        else:
            total = 0
        lines.append("总步数：" + str(total))

        # 保存到桌面(找不到桌面就退回当前工作目录, 不再使用云端 IDE 的残留路径)
        desktop = os.path.join(os.path.expanduser("~"), "Desktop")
        if not os.path.isdir(desktop):
            desktop = os.getcwd()
        filename = f"复盘_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        filepath = os.path.join(desktop, filename)

        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write("\n".join(lines))
            print(f"复盘已保存：{filepath}")
        except Exception as e:
            print(f"保存复盘失败：{e}")

    # ---------------- 其他操作 ----------------
    def on_level_change(self):
        self.ai.set_level(self.level_var.get())

    def on_endgame(self):
        """残局学习选择"""
        if self.ai_thinking:
            return
        win = tk.Toplevel(self.root)
        win.title("选择残局")
        win.geometry("280x220")
        win.resizable(False, False)
        tk.Label(win, text="选择经典残局：", font=("微软雅黑", 11)).pack(pady=10)
        for name, fen in ENDGAMES.items():
            btn = tk.Button(win, text=name, font=("微软雅黑", 10),
                           command=lambda n=name, f=fen: self._load_endgame(f, win))
            btn.pack(fill=tk.X, padx=20, pady=2)

    def _load_endgame(self, fen, win):
        """加载残局"""
        if self.ai_thinking:
            return
        win.destroy()
        self.board = Board(fen)
        self.selected = None
        self.legal_targets = []
        self.last_move = None
        self.move_log = []
        self.game_over = False
        self.log_text.delete("1.0", tk.END)
        self.info_var.set("")
        self.winrate_var.set("")          # 清掉上一局的胜率, 否则会残留
        self.last_ai_score = None
        self._ai_error_shown = False
        self.status_var.set("残局模式 - 你执红")
        self.redraw()
        # 载入的局面可能一上来就终局/被将军, 交给统一的终局检查处理
        self._check_end()

    def new_game(self):
        if self.ai_thinking:
            return
        self.board = Board()
        self.selected = None
        self.legal_targets = []
        self.last_move = None
        self.move_log = []
        self.game_over = False
        self.log_text.delete("1.0", tk.END)
        self.status_var.set("你执红先行")
        self.info_var.set("")
        self.winrate_var.set("")
        self.last_ai_score = None
        self._ai_error_shown = False
        self.redraw()

    def undo(self):
        if self.ai_thinking or self.game_over:
            return
        # 撤销一整个回合(AI+自己), 至少撤两步; 开局只走了0/1步则撤到初始
        n = len(self.board.history)
        steps = 2 if n >= 2 else n
        for _ in range(steps):
            self.board.undo_move()
        if self.move_log and steps == 2:
            self.move_log.pop()
            lines = self.log_text.get("1.0", tk.END).splitlines()
            self.log_text.delete("1.0", tk.END)
            for line in lines[:-1]:
                self.log_text.insert(tk.END, line + "\n")
        self.selected = None
        self.legal_targets = []
        # 恢复"上一步"标记: 撤完后若棋盘非初始, 用最近一次历史记录重建
        self.last_move = None
        if self.board.history:
            fr, fc, tr, tc, p, cap = self.board.history[-1]
            self.last_move = Move(fr, fc, tr, tc, cap)
        self.status_var.set("轮到你了")
        self.info_var.set("")
        self.redraw()

    def _append_log(self, idx, red_t, black_t):
        self.log_text.insert(tk.END, f"{idx:>2}. {red_t:<6} {black_t}\n")
        self.log_text.see(tk.END)


def main():
    root = tk.Tk()
    app = ChessApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
