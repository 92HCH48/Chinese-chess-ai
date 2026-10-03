# -*- coding: utf-8 -*-
"""
开局库(Opening Book): 从大师棋谱中提取前 N 步, 按局面哈希建立索引。
AI 在 choose_move 时先查开局库, 命中则直接选用, 节省搜索时间且开局更专业。
"""

import os
import json
import random

from board import Board, RED
from kifu_parser import _read_text, _clean_text, _CN_RE, _COORD_RE, _ICCS_RE
from kifu_parser import parse_chinese_move, parse_coord_move, parse_iccs_move
from ai import board_hash, ZOBRIST_PIECE, ZOBRIST_SIDE


# 开局库默认提取前 N 步
DEFAULT_BOOK_DEPTH = 12


def _parse_game_moves(filepath, max_moves=DEFAULT_BOOK_DEPTH):
    """从一个棋谱文件中提取前 max_moves 步合法走法, 返回 [(hash, move), ...]。"""
    text = _clean_text(_read_text(filepath))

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

    return entries


def build_opening_book(kifu_dir='kifu', max_depth=DEFAULT_BOOK_DEPTH):
    """遍历棋谱目录, 构建开局库字典 {hash_hex: [uci_move, ...]}。"""
    book = {}
    if not os.path.exists(kifu_dir):
        print(f"[开局库] 目录不存在: {kifu_dir}")
        return book

    files = [f for f in os.listdir(kifu_dir)
             if f.endswith(('.txt', '.cchess', '.pgn'))]
    print(f"[开局库] 从 {len(files)} 个棋谱文件构建开局库(前{max_depth}步)...")

    total_entries = 0
    for fname in files:
        entries = _parse_game_moves(os.path.join(kifu_dir, fname), max_depth)
        for h, uci in entries:
            key = format(h, '016x')
            if key not in book:
                book[key] = []
            if uci not in book[key]:
                book[key].append(uci)
            total_entries += 1

    print(f"[开局库] 构建完成: {len(book)} 个局面, {total_entries} 条走法")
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
    """查询当前局面在开局库中的走法。返回 uci 字符串或 None。"""
    if not book:
        return None
    h = format(board_hash(board), '016x')
    moves = book.get(h)
    if not moves:
        return None
    # 如果有多条走法, 随机选择(增加变化性)
    return random.choice(moves)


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
