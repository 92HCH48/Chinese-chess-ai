# -*- coding: utf-8 -*-
"""
开局库(Opening Book): 从大师棋谱中提取前 N 步, 按局面哈希建立索引。
AI 在 choose_move 时先查开局库, 命中则直接选用, 节省搜索时间且开局更专业。
"""

import os
import json
import random
import re

from board import Board, RED, INIT_FEN
from kifu_parser import _read_text, _clean_text, _CN_RE, _COORD_RE, _ICCS_RE
from kifu_parser import parse_chinese_move, parse_coord_move, parse_iccs_move
from ai import board_hash, ZOBRIST_PIECE, ZOBRIST_SIDE


# 开局库默认提取前 N 步
DEFAULT_BOOK_DEPTH = 12

# 棋谱文件里的棋盘头: "# FEN 1r1k2P2/4P4/... r - - 0 1"
_FEN_LINE_RE = re.compile(r'^\s*#\s*FEN\s+(\S+)', re.I | re.M)


def _file_start_board(text):
    """返回文件声明的起始棋盘(FEN 的摆子部分), 没有则返回 None。"""
    m = _FEN_LINE_RE.search(text)
    return m.group(1) if m else None


def _parse_game_moves(filepath, max_moves=DEFAULT_BOOK_DEPTH):
    """从一个棋谱文件中提取前 max_moves 步合法走法。

    返回 (entries, kind):
      entries 为 [(hash, move), ...];
      kind 为 'cn' / 'coord' / 'iccs', 或者 'fen' 表示该文件不是从标准开局
      摆子(残局/排局/中局测验), 因此对开局库没有意义。

    注意: 本函数始终从标准开局摆子, 因此必须显式跳过带 "# FEN" 头的文件。
    否则那些排局的第一步只要"碰巧"在标准局面下合法, 就会被当成正常开局写进
    开局库(实测 e0e1 帅五进一、i0i1 车一进一 这类大师从不下出的着法就是这么
    进来的)。
    """
    text = _clean_text(_read_text(filepath))

    start_board = _file_start_board(text)
    if start_board is not None and start_board != INIT_FEN.split()[0]:
        return [], 'fen'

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

    entries = []
    board = Board()
    count = 0
    for tok in tokens:
        if count >= max_moves:
            break
        # 记录当前局面的哈希 -> 走法
        h = board_hash(board)
        move = try_move(tok, board)
        if move is None:
            break
        entries.append((h, move.uci()))
        board.make_move(move)
        count += 1

    return entries, kind


def build_opening_book(kifu_dir='kifu', max_depth=DEFAULT_BOOK_DEPTH,
                       recursive=True, include_cn=False):
    """遍历棋谱目录, 构建开局库字典 {hash_hex: [uci_move, ...]}。

    两点关键修正:
    1. 原来只扫 kifu/ 顶层, 而大师棋谱在 kifu/master|opening|endgame/ 三个
       子目录里, 所以 1000+ 局棋谱一局都没进开局库(库里只有顶层 auto_*.txt
       的 42 个局面)。默认改成递归遍历。
    2. 顶层的 auto_*.txt 是本项目 make_kifu.py 用中文记谱生成、再用
       parse_chinese_move 读回的, 而这个来回转换被验证约 96% 不正确
       (notation.py 的列编号与解析器方向相反), 会往开局库里塞进"合法但
       大师从没下过"的着法。默认只收录 iccs/coord 格式(爬虫抓来的真实棋谱),
       CN 文件需要显式 include_cn=True 才参与。
    """
    book = {}
    if not os.path.exists(kifu_dir):
        print(f"[开局库] 目录不存在: {kifu_dir}")
        return book

    exts = ('.txt', '.cchess', '.pgn')
    files = []
    if recursive:
        for root, _dirs, names in os.walk(kifu_dir):
            for n in names:
                if n.endswith(exts):
                    files.append(os.path.join(root, n))
    else:
        files = [os.path.join(kifu_dir, f) for f in os.listdir(kifu_dir)
                 if f.endswith(exts)]
    files.sort()
    print(f"[开局库] 从 {len(files)} 个棋谱文件构建开局库(前{max_depth}步)...")

    total_entries = 0
    parsed_files = 0
    skipped_cn = 0
    skipped_fen = 0
    skipped_empty = 0
    for path in files:
        entries, kind = _parse_game_moves(path, max_depth)
        if kind == 'cn' and not include_cn:
            skipped_cn += 1
            continue
        if kind == 'fen':
            skipped_fen += 1
            continue
        if not entries:
            skipped_empty += 1
            continue
        parsed_files += 1
        for h, uci in entries:
            key = format(h, '016x')
            slot = book.setdefault(key, {})
            # 记录频次: 只有这样查库时才能按"大师走过的比例"抽样, 否则
            # 只出现过 1 次的冷门着法和 270 次的炮二平五等概率。
            slot[uci] = slot.get(uci, 0) + 1
            total_entries += 1

    print(f"[开局库] 构建完成: {len(book)} 个局面, {total_entries} 条走法 "
          f"(采用 {parsed_files} 个文件; 跳过 CN 记谱 {skipped_cn} 个, "
          f"非标准开局(带# FEN) {skipped_fen} 个, 解析失败 {skipped_empty} 个)")
    return book


def save_opening_book(book, filepath='model/opening_book.json'):
    """将开局库保存为 JSON 文件。"""
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(book, f)
    print(f"[开局库] 已保存到 {filepath}")


def load_opening_book(filepath='model/opening_book.json'):
    """从 JSON 文件加载开局库。"""
    if not os.path.exists(filepath):
        return {}
    with open(filepath, 'r', encoding='utf-8') as f:
        book = json.load(f)
    print(f"[开局库] 已加载 {len(book)} 个局面")
    return book


def lookup_opening_book(board, book):
    """查询当前局面在开局库中的走法。返回 uci 字符串或 None。

    走法按大师棋谱里出现的频次加权抽样, 而不是等概率乱选 —— 这样开局既有
    变化, 又不会有一半概率走出只有一局用过的冷门着法。
    旧格式(值为 list)自动退回等概率选择。
    """
    if not book:
        return None
    h = format(board_hash(board), '016x')
    entry = book.get(h)
    if not entry:
        return None
    if isinstance(entry, dict):
        moves = list(entry.keys())
        weights = list(entry.values())
        return random.choices(moves, weights=weights, k=1)[0]
    # 兼容旧格式 {hash: [move, ...]}
    return random.choice(entry)


def uci_to_move(board, uci_str):
    """将 uci 字符串(如 e2e4) 转换为 Move 对象, 找不到返回 None。"""
    if not uci_str or len(uci_str) != 4:
        return None
    cmap = dict(zip('abcdefghi', range(9)))
    try:
        fc = cmap[uci_str[0]]
        fr = 9 - int(uci_str[1])
        tc = cmap[uci_str[2]]
        tr = 9 - int(uci_str[3])
    except (KeyError, ValueError):
        return None
    for m in board.gen_legal_moves():
        if m.fr == fr and m.fc == fc and m.tr == tr and m.tc == tc:
            return m
    return None


if __name__ == '__main__':
    # 原来全项目没有任何地方调用 build_opening_book, 开局库永远是旧的 42 个
    # 局面。现在可以直接运行:  python opening_book.py
    import argparse
    ap = argparse.ArgumentParser(description='从棋谱目录重建开局库')
    ap.add_argument('--kifu-dir', default='kifu')
    ap.add_argument('--out', default='model/opening_book.json')
    ap.add_argument('--max-depth', type=int, default=DEFAULT_BOOK_DEPTH,
                    help='每局最多收录前 N 步')
    ap.add_argument('--no-recursive', action='store_true',
                    help='只扫 kifu/ 顶层(旧行为)')
    ap.add_argument('--include-cn', action='store_true',
                    help='也收录中文记谱文件(默认跳过, 因为记谱/解析来回转换'
                         '不可靠)')
    args = ap.parse_args()

    _book = build_opening_book(args.kifu_dir, args.max_depth,
                               recursive=not args.no_recursive,
                               include_cn=args.include_cn)
    if _book:
        save_opening_book(_book, args.out)
    else:
        print('[开局库] 没有解析到任何走法, 不覆盖已有文件')
