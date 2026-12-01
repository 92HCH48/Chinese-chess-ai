# -*- coding: utf-8 -*-
"""
棋谱解析器 (纯CPU): 中文记谱/ICCS -> (局面张量, 走子目标) 样本
"""

import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from board import Board, Move, RED, BLACK
from encode import board_to_tensor, move_target_index, legal_mask_from_moves

CN_NUM = {'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9,
          '１':1,'２':2,'３':3,'４':4,'５':5,'６':6,'７':7,'８':8,'９':9,
          '1':1,'2':2,'3':3,'4':4,'5':5,'6':6,'7':7,'8':8,'9':9}
CN_PIECE = {'车':'r','马':'n','相':'b','仕':'a','帅':'k','炮':'c','兵':'p',
            '車':'r','馬':'n','象':'b','士':'a','将':'k','砲':'c','卒':'p',
            '帥':'k','將':'k'}


def _move_eq(m, fr, fc, tr, tc):
    return m.fr == fr and m.fc == fc and m.tr == tr and m.tc == tc


def _find_legal(board, fr, fc, tr, tc):
    """在合法走法中找坐标匹配的，找不到返回 None"""
    for m in board.gen_legal_moves():
        if _move_eq(m, fr, fc, tr, tc):
            return m
    return None


def parse_chinese_move(s, board):
    """解析单步中文记谱。"""
    s = s.strip()
    if len(s) < 4:
        return None
    piece = CN_PIECE.get(s[0])
    if not piece:
        return None

    col_raw = CN_NUM.get(s[1])
    if not col_raw:
        return None

    # 起点列：红一路=右手c8 (9-col_raw)；黑1路=左手c0 (col_raw-1)
    if board.side == RED:
        start_col = 9 - col_raw
        fwd = -1  # 红方向上（行号减小）
    else:
        start_col = col_raw - 1
        fwd = 1

    action = s[2]
    end_raw = CN_NUM.get(s[3])
    if not end_raw:
        return None

    # 找该列该方棋子
    starts = [r for r in range(10)
              if board.grid[r][start_col] != '.'
              and board.grid[r][start_col].lower() == piece
              and Board.side_of(board.grid[r][start_col]) == board.side]
    if not starts:
        return None

    straight_pieces = ('r', 'c', 'p', 'k')  # 车炮兵帅/将：进退走直线
    # 原来的列表漏了 'k', 于是 "帅五进一" / "将5进1" 被当成"目标路数"处理,
    # 永远解析失败(而且失败一次会让整局棋谱在这一步之后全部错位)。

    for sr in starts:
        if action == '平':
            tc = 9 - end_raw if board.side == RED else end_raw - 1
            m = _find_legal(board, sr, start_col, sr, tc)
            if m:
                return m
        else:
            direction = fwd if action == '进' else -fwd
            if piece in straight_pieces:
                tr = sr + direction * end_raw
                tc = start_col
            else:
                # 马相仕帅：end_raw 是目标路数
                tc = 9 - end_raw if board.side == RED else end_raw - 1
                # 行偏移需从合法走法中匹配列号; 并且必须校验进退方向 —— 原来
                # 只要目标列相同就返回第一个匹配, 而同一目标列往往既有进也有退
                # 的走法, 于是 "马五进三" 可能被解析成往后退的那一步。
                for m in board.gen_legal_moves():
                    if m.fr == sr and m.fc == start_col and m.tc == tc \
                            and (m.tr - m.fr) * direction > 0:
                        return m
                continue
            m = _find_legal(board, sr, start_col, tr, tc)
            if m:
                return m
    return None


def parse_iccs_move(s, board):
    s = s.strip().lower()
    if len(s) != 4:
        return None
    cmap = dict(zip('abcdefghi', range(9)))
    try:
        fc = cmap[s[0]]; fr = 9 - int(s[1])
        tc = cmap[s[2]]; tr = 9 - int(s[3])
    except (KeyError, ValueError):
        return None
    return _find_legal(board, fr, fc, tr, tc)


def parse_coord_move(s, board):
    """坐标带横杠格式: H2-E2 (列A-I, 行0-9自红底线起)。"""
    s = s.strip().lower().replace(' ', '')
    if '-' not in s:
        return None
    cmap = dict(zip('abcdefghi', range(9)))
    try:
        a, b = s.split('-', 1)
        fc = cmap[a[0]]; fr = 9 - int(a[1])
        tc = cmap[b[0]]; tr = 9 - int(b[1])
    except (KeyError, ValueError, IndexError):
        return None
    return _find_legal(board, fr, fc, tr, tc)


# 中文走法正则：棋子 + 路数 + 动作 + 参数
# 路数和参数同时接受中文数字、全角数字、ASCII数字
_PIECES = '车马炮兵卒仕士相象帅将車馬砲兵卒士象帥將'
_NUMS = '一二三四五六七八九１２３４５６７８９123456789'
_CN_RE = re.compile(
    r'[' + _PIECES + r']'
    r'[' + _NUMS + r']'
    r'[进退平]'
    r'[' + _NUMS + r']')
_ICCS_RE = re.compile(r'[a-i][0-9][a-i][0-9]')
# 坐标带横杠: H2-E2 (大小写均可, 允许横杠两侧空格)
_COORD_RE = re.compile(r'[A-Ia-i][0-9]\s*-\s*[A-Ia-i][0-9]')


def _clean_text(text):
    """清洗网页棋谱杂质：回合编号、结果、记谱后缀等。"""
    # 回合编号: 1. / 1、/ 1． / [1]
    text = re.sub(r'[\[\(]?\d+[\]\)]?\s*[\.\．、]\s*', ' ', text)
    # 终局标记
    text = re.sub(r'[红黑]方?(胜|胜定|获胜)|[1-9]\s*[-:：]\s*[0-9]|'
                  r'红胜|黑胜|和棋|先胜|先和|胜|负|和', ' ', text)
    # 常见注释标记花括号/圆括号内容（象棋评注常用 {...}）
    text = re.sub(r'\{[^}]*\}', ' ', text)
    text = re.sub(r'（[^）]*）', ' ', text)
    text = re.sub(r'\([^)]*\)', ' ', text)
    return text


def _read_text(filepath):
    """自动识别编码读取文本，兼容 UTF-8/GBK/GB18030/UTF-16。"""
    with open(filepath, 'rb') as f:
        raw = f.read()
    for enc in ('utf-8-sig', 'utf-8', 'gb18030', 'gbk', 'utf-16'):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return raw.decode('utf-8', errors='ignore')


def parse_game_file(filepath, quiet=True):
    """解析一个棋谱文件（一个文件里可能含多局，遇到非法走法就开新局）。

    返回 (samples, game_lengths):
      samples      : [(tensor(15,10,9) uint8, target_idx, legal_mask(90,) uint8)]
      game_lengths : 该文件里每一局的样本数

    局面张量用 uint8（平面本来就是 0/1）; 合法掩码用于"只统计合法着法"的
    指标 —— 以前把 90 个格子全算进分母，把 55% 的真实命中率报成了 22.8%。
    """
    samples = []
    game_lengths = []
    cur_len = 0

    text = _clean_text(_read_text(filepath))

    # 检测爬虫生成的自定义初始局面头："# FEN: ..."（残局/古谱）
    fen_match = re.search(r'FEN\s*[:：]?\s*(\S+(?:\s+\S+){0,5})', text)
    start_fen = fen_match.group(1).strip() if fen_match else None

    cn_moves = _CN_RE.findall(text)
    coord_moves = _COORD_RE.findall(text)
    iccs_moves = _ICCS_RE.findall(text)
    if cn_moves:
        tokens, kind = cn_moves, 'cn'
    elif coord_moves:
        tokens, kind = coord_moves, 'coord'
    else:
        tokens, kind = iccs_moves, 'iccs'

    def try_move(tok, b):
        if kind == 'cn':
            return parse_chinese_move(tok, b)
        if kind == 'coord':
            return parse_coord_move(tok, b)
        return parse_iccs_move(tok, b)

    def fresh():
        return Board(start_fen) if start_fen else Board()

    board = fresh()

    for tok in tokens:
        move = try_move(tok, board)

        if move is None:
            # 当前局走不通：若非空局则结算这一局，重置棋盘再试同一着
            if cur_len:
                game_lengths.append(cur_len)
                cur_len = 0
            board = fresh()
            move = try_move(tok, board)
            if move is None:
                # 仍失败，说明这着确实无法识别，跳过
                continue

        samples.append((board_to_tensor(board, dtype=np.uint8),
                        move_target_index(move),
                        legal_mask_from_moves(board.gen_legal_moves())))
        board.make_move(move)
        cur_len += 1

    if cur_len:
        game_lengths.append(cur_len)

    if not quiet:
        print(f"    {os.path.basename(filepath)}: "
              f"{len(game_lengths)} 局 / {len(samples)} 步")
    return samples, game_lengths


def build_dataset_from_folder(folder='kifu', max_games=None, recursive=True,
                              quiet=True):
    """遍历棋谱目录, 返回 (X, P, M, G):

      X : (N, 15, 10, 9) uint8   局面张量
      P : (N,) int64             大师着法的目标格序号
      M : (N, 90) uint8          合法目标格掩码
      G : (N,) int32             对局编号(全局唯一), 用于按对局切分训练/验证集

    用 uint8 而不是 float32: 平面本来就是 0/1, 5.2 万个样本从 283 MB 降到
    71 MB（再加掩码 5 MB）, 训练时按 batch 转 float32 的代价可以忽略。
    """
    if not os.path.exists(folder):
        print(f"[棋谱] 目录不存在: {folder}")
        return (np.zeros((0, 15, 10, 9), dtype=np.uint8),
                np.zeros(0, dtype=np.int64),
                np.zeros((0, 90), dtype=np.uint8),
                np.zeros(0, dtype=np.int32))

    if recursive:
        files = []
        for root, _dirs, names in os.walk(folder):
            for n in names:
                if n.endswith(('.txt', '.cchess', '.pgn')):
                    files.append(os.path.join(root, n))
        files.sort()
    else:
        files = [os.path.join(folder, f) for f in os.listdir(folder)
                 if f.endswith(('.txt', '.cchess', '.pgn'))]

    if max_games:
        # 注意: 这里按"文件"截断(一个文件可能含多局), 保持与原行为一致
        files = files[:max_games]

    print(f"[棋谱] 找到 {len(files)} 个文件, 开始解析...", flush=True)

    all_samples = []
    all_groups = []
    gid = 0
    for i, f in enumerate(files):
        samples, lengths = parse_game_file(f, quiet=quiet)
        all_samples.extend(samples)
        for L in lengths:
            all_groups.extend([gid] * L)
            gid += 1
        if not quiet and (i % 100 == 0 or i == len(files) - 1):
            print(f"  [{i+1}/{len(files)}] 累计 {len(all_samples)} 步 / "
                  f"{gid} 局", flush=True)

    n = len(all_samples)
    if n == 0:
        print("[棋谱] 没有解析出任何样本")
        return (np.zeros((0, 15, 10, 9), dtype=np.uint8),
                np.zeros(0, dtype=np.int64),
                np.zeros((0, 90), dtype=np.uint8),
                np.zeros(0, dtype=np.int32))

    X = np.stack([s[0] for s in all_samples])
    P = np.array([s[1] for s in all_samples], dtype=np.int64)
    M = np.stack([s[2] for s in all_samples])
    G = np.array(all_groups, dtype=np.int32)
    print(f"[棋谱] 共 {n} 个局面 / {gid} 局 | X{X.shape} {X.nbytes/1e6:.1f} MB",
          flush=True)
    return X, P, M, G
