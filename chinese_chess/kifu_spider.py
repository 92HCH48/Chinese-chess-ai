# -*- coding: utf-8 -*-
"""
东萍象棋网(dpxq.com)棋谱批量爬虫
================================
功能：
  1. 遍历三大分区：大师实战 / 开局布局 / 残局古谱
  2. 把网页里的 DhtmlXQ 坐标棋谱转成 ICCS 文本，自动分目录存到 kifu/
  3. 断点续爬 + 自动去重（model/spider_state.json），重复运行绝不抓重
  4. 每次运行默认最多抓 300 局，自带限速/重试/礼貌抓取
  5. 残局/古谱的自定义初始局面自动转成 FEN 头写在文件第一行

用法（在本目录下）：
  python kifu_spider.py                # 默认抓 300 局
  python kifu_spider.py --limit 50     # 本次只抓 50 局
  python kifu_spider.py --reset        # 清空进度，从头开始
输出目录：
  kifu/master/   大师实战
  kifu/opening/  开局布局
  kifu/endgame/  残局古谱
"""

import argparse
import json
import os
import random
import re
import sys
import time
from urllib.parse import urljoin, urlsplit, urlunsplit, unquote, quote

try:
    from urllib.request import Request, urlopen
    from urllib.error import URLError, HTTPError
except Exception:  # pragma: no cover
    print("需要 Python3 标准库 urllib，请用 Python3 运行。")
    raise

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from board import Board, Move  # noqa: E402

# ----------------------------------------------------------------------
# 配置
# ----------------------------------------------------------------------
BASE = "http://www.dpxq.com"

# 三大分区根目录（相对 BASE）。顺序就是采集优先级。
SECTIONS = [
    {
        "key": "master",
        "name": "大师实战",
        "outdir": "kifu/master",
        "roots": ["/hldcg/share/chess_大师对局/"],
    },
    {
        "key": "opening",
        "name": "开局布局",
        "outdir": "kifu/opening",
        "roots": [
            "/hldcg/share/chess_象棋谱大全/象棋谱大全-现代棋书专集/",
        ],
    },
    {
        "key": "endgame",
        "name": "残局古谱",
        "outdir": "kifu/endgame",
        "roots": [
            "/hldcg/share/xiangqigupu/",
            "/hldcg/share/chess_象棋谱大全/象棋谱大全-近现代残排局/",
            "/hldcg/share/chess_象棋谱大全/象棋谱大全-古谱残局/",
        ],
    },
]

STATE_FILE = "model/spider_state.json"

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

# 礼貌抓取：两次请求间隔（秒），在区间内随机
SLEEP_RANGE = (0.8, 2.0)
# 每个分区最多扫描多少个目录页（防止在巨库里无限下钻，足够覆盖数万局）
MAX_DIR_PAGES_PER_SECTION = 400

# 每轮优先抓多少局已发现的游戏，抽空后才去探索新目录
DRAIN_BATCH = 50
# 一局至少多少合法着法才保留（太短的开局/残谱没训练价值）
MIN_MOVES = 6
HTTP_RETRY = 3
HTTP_TIMEOUT = 20

# 游戏页链接：view_m / view_u / view_w ... 任意单字母 + 数字
GAME_RE = re.compile(r'view_[a-z]_(\d+)\.html')
HREF_RE = re.compile(r'href=["\']([^"\']+)["\']', re.I)


# ----------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------
def encode_url(url):
    """对路径/查询中的非 ASCII 字符做 percent-encode（东萍用中文目录名）。"""
    parts = urlsplit(url)
    path = quote(parts.path, safe="/%")
    query = quote(parts.query, safe="=&%?")
    return urlunsplit((parts.scheme, parts.netloc, path, query, parts.fragment))


def http_get(url):
    """带重试的 GET，返回解码后的文本（优先 GB18030）。"""
    last_err = None
    safe_url = encode_url(url)
    for attempt in range(HTTP_RETRY):
        try:
            req = Request(safe_url, headers={
                "User-Agent": UA,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "zh-CN,zh;q=0.9",
                "Connection": "close",
            })
            with urlopen(req, timeout=HTTP_TIMEOUT) as resp:
                raw = resp.read()
            for enc in ("gb18030", "gbk", "utf-8"):
                try:
                    return raw.decode(enc)
                except (UnicodeDecodeError, UnicodeError):
                    continue
            return raw.decode("utf-8", errors="ignore")
        except (HTTPError, URLError, TimeoutError, OSError) as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1) + random.random())
    raise RuntimeError(f"抓取失败 {url}: {last_err}")


def polite_sleep():
    time.sleep(random.uniform(*SLEEP_RANGE))


# ----------------------------------------------------------------------
# DhtmlXQ 解析
# ----------------------------------------------------------------------
def _field(html, name):
    tag = r"DhtmlXQ_%s" % name
    var_val = None
    m = re.search(r"var %s\s*=\s*'([^']*)'" % tag, html)
    if m:
        var_val = m.group(1)
    tag_val = ""
    m = re.search(r'\[%s\](.*?)\[/%s\]' % (tag, tag), html, re.S)
    if m:
        tag_val = m.group(1)
    # 变量优先，但变量为空时回退到标签（如 binit 常在标签里）
    val = var_val if var_val else tag_val
    # 剥掉内容里可能嵌套的同名标签
    inner = re.search(r'\[%s\](.*?)\[/%s\]' % (tag, tag), val, re.S)
    if inner:
        val = inner.group(1)
    return val.strip()


def binit_to_fen(binit):
    """
    把东萍 binit 初始局面串转成 FEN（行棋方固定红先）。
    棋子固定顺序（先红16、后黑16）：
      红: R N B A K A B N R C C P P P P P
      黑: r n b a k a b n r c c p p p p p
    每颗棋子两位：列号(0-8) + 棋盘行号(0-9，左上为(0,0))；缺子用 99。
    （view_m 与 view_u 页面均按此约定；标准开局串可正确还原。）
    """
    if not binit or len(binit) < 64:
        return None
    pairs = [binit[i:i + 2] for i in range(0, len(binit), 2)]
    if len(pairs) < 32:
        return None
    grid = [["."] * 9 for _ in range(10)]
    slots = list("RNBAKABNRCCPPPPP") + list("rnbakabnrccppppp")
    for pr, ch in zip(pairs[:32], slots):
        if pr == "99":
            continue
        try:
            c, r = int(pr[0]), int(pr[1])
        except ValueError:
            continue
        if 0 <= r < 10 and 0 <= c < 9:
            grid[r][c] = ch

    rows = []
    for r, row in enumerate(grid):
        s, empty = "", 0
        for ch in row:
            if ch == ".":
                empty += 1
            else:
                if empty:
                    s += str(empty)
                    empty = 0
                s += ch
        if empty:
            s += str(empty)
        rows.append(s)
    return "/".join(rows) + " r - - 0 1"


def decode_game(html, url=""):
    """
    解析一个游戏页，返回 (fen_or_None, [uci,...], meta)。
    用棋盘引擎逐步校验，丢弃首个非法着法之后的内容。
    着法坐标映射统一为 (fr=b, fc=a, tr=d, tc=c)；初始局面见 binit_to_fen。
    """
    binit = _field(html, "binit")
    fen = binit_to_fen(binit) if binit else None

    board = Board(fen) if fen else Board()

    raw_moves = _field(html, "movelist")
    digits = re.sub(r"\D", "", raw_moves)

    ucis = []
    for i in range(0, len(digits) - 3, 4):
        a, b, c, d = (int(digits[i]), int(digits[i + 1]),
                      int(digits[i + 2]), int(digits[i + 3]))
        # 东萍坐标 (a,b)->(c,d)：棋盘 (fr=b, fc=a, tr=d, tc=c)
        move = None
        for L in board.gen_legal_moves():
            if L.fr == b and L.fc == a and L.tr == d and L.tc == c:
                move = L
                break
        if move is None:
            break  # 主着法到此为止（后面可能是变着/损坏数据）
        ucis.append(move.uci())
        board.make_move(move)

    meta = {
        "title": _field(html, "title"),
        "event": _field(html, "event"),
        "red": _field(html, "redname"),
        "black": _field(html, "blackname"),
        "result": _field(html, "result"),
        "open": _field(html, "open"),
        "date": _field(html, "date"),
    }
    return fen, ucis, meta


# ----------------------------------------------------------------------
# 目录遍历
# ----------------------------------------------------------------------
def normalize_url(base_url, href):
    absu = urljoin(base_url, href)
    parts = urlsplit(absu)
    # 去掉查询串和片段，去掉常见的会话参数
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def is_subdir(url, parent_url):
    """url 是否是 parent_url 目录下的更深目录（用于只在本站目录树内下钻）。"""
    if not url.startswith(BASE + "/hldcg/share/"):
        return False
    if GAME_RE.search(url):
        return False
    # 按路径段判断，避免根目录前缀造成的字符串误匹配
    p_seg = [s for s in urlsplit(parent_url).path.split("/") if s]
    u_seg = [s for s in urlsplit(url).path.split("/") if s]
    return len(u_seg) > len(p_seg) and u_seg[:len(p_seg)] == p_seg


def extract_links(html, page_url, parent_path):
    """从目录页提取 (游戏URL集合, 子目录URL集合)。"""
    games, subdirs = [], []
    p_seg = [s for s in parent_path.split("/") if s]
    for href in HREF_RE.findall(html):
        url = normalize_url(page_url, href)
        gm = GAME_RE.search(url)
        if gm:
            games.append(url)
            continue
        u_seg = [s for s in urlsplit(url).path.split("/") if s]
        # 只在 /hldcg/share/ 目录树内、且严格深一级以上
        if (url.startswith(BASE + "/hldcg/share/")
                and not gm
                and len(u_seg) > len(p_seg)
                and u_seg[:len(p_seg)] == p_seg):
            subdirs.append(url)
    # 去重保序
    return _uniq(games), _uniq(subdirs)


def norm_dir(path_or_url):
    """目录路径统一规范化：取 path、解码 percent-encode、去尾斜杠。"""
    p = urlsplit(path_or_url).path if "://" in path_or_url else path_or_url
    return unquote(p).rstrip("/")


def _uniq(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# ----------------------------------------------------------------------
# 状态（断点/去重）
# ----------------------------------------------------------------------
def default_state():
    return {
        "done": {},          # game_id -> {cat,file,title}
        "seen_dirs": [],     # 已扫描目录页
        "dir_frontier": {},  # section_key -> [url,...]
        "game_queue": {},    # section_key -> [url,...]
        "section_idx": 0,
        "stats": {"master": 0, "opening": 0, "endgame": 0},
    }


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                st = json.load(f)
            # 补齐缺字段
            base = default_state()
            base.update(st)
            return base
        except (ValueError, OSError):
            pass
    return default_state()


def save_state(st):
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATE_FILE)


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def safe_filename(s, maxlen=40):
    s = re.sub(r'[\\/:*?"<>|\s]+', "_", s.strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return (s[:maxlen] or "game")


def save_game(cat, outdir, game_id, fen, ucis, meta):
    os.makedirs(outdir, exist_ok=True)
    fname = "%s_%s.txt" % (game_id, safe_filename(meta.get("title", "")))
    path = os.path.join(outdir, fname)
    lines = []
    if fen:
        lines.append("# FEN " + fen)
    head = meta.get("title", "")
    if head:
        lines.append("# " + head)
    if meta.get("event"):
        lines.append("# 赛事: " + meta["event"] +
                     ((" " + meta["date"]) if meta.get("date") else ""))
    if meta.get("red") or meta.get("black"):
        lines.append("# 红方: %s   黑方: %s   结果: %s" % (
            meta.get("red", ""), meta.get("black", ""),
            meta.get("result", "")))
    lines.append("# 共%d着" % len(ucis))
    lines.extend(ucis)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def ensure_section_init(st, section):
    key = section["key"]
    st["dir_frontier"].setdefault(key, [norm_dir(r) for r in section["roots"]])
    st["game_queue"].setdefault(key, [])


def crawl(limit, verbose=True):
    st = load_state()
    downloaded = 0

    while downloaded < limit:
        # 选当前分区（循环中推进 section_idx）
        if st["section_idx"] >= len(SECTIONS):
            if verbose:
                print("\n所有分区都已扫描完毕，没有新棋谱可抓。")
            break
        section = SECTIONS[st["section_idx"]]
        key = section["key"]
        ensure_section_init(st, section)

        got = crawl_section(section, st, limit - downloaded, verbose)
        downloaded += got

        if got == 0:
            # 该分区彻底耗尽 -> 进下一个分区
            st["section_idx"] += 1
            save_state(st)
            continue
        save_state(st)

    save_state(st)
    if verbose:
        print("\n================ 本次结果 ================")
        print("本次新抓: %d 局" % downloaded)
        print("累计: master=%d opening=%d endgame=%d 总计=%d" % (
            st["stats"]["master"], st["stats"]["opening"],
            st["stats"]["endgame"], len(st["done"])))
        print("==========================================")
    return downloaded


def crawl_section(section, st, budget, verbose):
    key = section["key"]
    outdir = section["outdir"]
    seen_dirs = set(st["seen_dirs"])
    dir_frontier = st["dir_frontier"][key]
    game_queue = st["game_queue"][key]
    pages_scanned = 0
    got = 0

    if verbose:
        print("\n>>> 分区【%s】输出到 %s" % (section["name"], outdir))

    while got < budget:
        # 1) 优先把已发现的游戏抓一批（落袋为安，避免把时间耗在爬目录树上）
        drained = 0
        while game_queue and got < budget and drained < DRAIN_BATCH:
            url = game_queue.pop(0)
            m = GAME_RE.search(url)
            game_id = m.group(1)
            if game_id in st["done"]:
                continue  # 已抓过，去重
            try:
                html = http_get(url)
                polite_sleep()
            except Exception as e:
                if verbose:
                    print("  [跳过] %s" % e)
                game_queue.append(url)  # 稍后重试
                continue

            fen, ucis, meta = decode_game(html, url)
            if len(ucis) < MIN_MOVES:
                # 太短，标记为已处理但不计入统计，避免反复抓
                st["done"][game_id] = {"cat": key, "file": "",
                                       "title": meta.get("title", "")}
                continue

            path = save_game(key, outdir, game_id, fen, ucis, meta)
            st["done"][game_id] = {"cat": key, "file": path,
                                   "title": meta.get("title", "")}
            st["stats"][key] += 1
            got += 1
            drained += 1
            if verbose:
                print("  [%s] %d着  %s" % (
                    section["name"], len(ucis),
                    meta.get("title", "")[:36]))
            # 每抓一局存一次，保证随时可安全中断
            save_state(st)

        # 若本批已抓到棋，则继续优先排空队列（不探索目录）
        if drained > 0:
            continue

        # 2) 游戏队列暂空 -> 扫描一个目录页补充新游戏/子目录
        if not dir_frontier:
            break  # 该分区目录全部扫完
        if pages_scanned >= MAX_DIR_PAGES_PER_SECTION:
            if verbose:
                print("  分区目录扫描页数已达上限(%d)，先抓队列中的棋谱。"
                      % MAX_DIR_PAGES_PER_SECTION)
            break

        durl = norm_dir(dir_frontier.pop(0))
        if durl in seen_dirs:
            continue
        try:
            html = http_get(BASE + durl + "/")
            polite_sleep()
        except Exception as e:
            if verbose:
                print("  [目录跳过] %s" % e)
            dir_frontier.append(durl)
            continue

        seen_dirs.add(durl)
        st["seen_dirs"] = sorted(seen_dirs)
        pages_scanned += 1

        full = BASE + durl + "/"
        games, subdirs = extract_links(html, full, durl)
        # 新发现、且历史没抓过的游戏入队
        for g in games:
            gm = GAME_RE.search(g)
            if gm and gm.group(1) not in st["done"] and g not in game_queue:
                game_queue.append(g)
        # 新子目录入队（放到队尾，深度优先但不会漏掉）
        for sd in subdirs:
            rel = norm_dir(sd)
            if rel not in seen_dirs and rel not in dir_frontier:
                dir_frontier.append(rel)

        save_state(st)
        if verbose:
            print("  扫描目录(p.%d): %s  新增待抓 %d，待下钻 %d" % (
                pages_scanned, unquote(durl)[:60], len(games), len(subdirs)))

    st["dir_frontier"][key] = dir_frontier
    st["game_queue"][key] = game_queue
    return got


def main():
    parser = argparse.ArgumentParser(description="东萍象棋网棋谱爬虫")
    parser.add_argument("--limit", type=int, default=300,
                        help="本次最多抓多少局（默认300）")
    parser.add_argument("--reset", action="store_true",
                        help="清空历史进度，从头开始")
    args = parser.parse_args()

    if args.reset and os.path.exists(STATE_FILE):
        os.remove(STATE_FILE)
        print("已清空进度。")

    # 以脚本所在目录为工作根，保证相对路径一致
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    crawl(args.limit)


if __name__ == "__main__":
    main()
