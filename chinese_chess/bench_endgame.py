# -*- coding: utf-8 -*-
"""古谱排局回归测试: 引擎能否走出排局的「正解首着」?

为什么用这个当指标
------------------
`kifu/endgame/` 下是《渊深海阔》等古谱的排局(杀法题)。每个文件自带
`# FEN 起始局面` 和一条正解着法序列, 所以:

  - 题目是古人出的, 不是我们自己构造的 -> 是**外部标准**, 不是内部对比
  - 每题自带标准答案 -> 评分完全客观, 不需要人工判断
  - 排局正解通常唯一(为连将杀而设) -> "首着是否走对"有明确含义

这是目前唯一能衡量"引擎能不能收尾"的指标 —— perft 只管着法是否合法,
对局胜率又太贵太吵。

口径说明(别夸大)
----------------
37.5% 这类数字是**保守下界**: 同一题可能还有别的也能赢的首着(会被判错),
古谱里也混着少量"红先和"的题(引擎去赢当然赢不了, 也判错)。

用法
----
    python bench_endgame.py                       # 随机 120 题, 400ms/步
    python bench_endgame.py --sample 200 --time-ms 800
    python bench_endgame.py --all                 # 全量 1094 题(较慢)
    python bench_endgame.py --modes search-hard   # 只跑一个配置

改动引擎后跑一遍, 和基线对比, 就是一次验收。
"""

import argparse
import os
import random
import re
import sys
import time

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from board import Board                     # noqa: E402
from player import make_player              # noqa: E402

ENDGAME_DIR = os.path.join(HERE, 'kifu', 'endgame')
FEN_RE = re.compile(r'^#\s*FEN\s+(.+?)\s*$', re.M)
# 排局着法是每行一个 ICCS 坐标(如 g6e6); 以 # 开头的注释行不会匹配
ICCS_RE = re.compile(r'^([a-i][0-9][a-i][0-9])\s*$', re.M)


# ---------- 配置登记表 ----------
# 新增配置只要在这里加一行; time_ms 会被 --time-ms 覆盖
def build_configs(time_ms):
    return {
        'search-normal': ('纯搜索 进阶(3层)',
                          {'mode': 'search', 'level': 'normal',
                           'time_ms': time_ms}),
        'search-hard': ('纯搜索 大师(5层)',
                        {'mode': 'search', 'level': 'hard',
                         'time_ms': time_ms}),
        'search-deep': ('纯搜索 10层',
                        {'mode': 'search', 'level': 'hard',
                         'max_depth': 10, 'time_ms': time_ms}),
        'hybrid-hard': ('混合 大师(5层+网络)',
                        {'mode': 'hybrid', 'level': 'hard',
                         'max_depth': 5, 'time_ms': time_ms}),
        'gpu-hard': ('GPU混合 大师(8层+torch)',
                     {'mode': 'gpu_hybrid', 'max_depth': 8,
                      'time_ms': time_ms, 'policy_weight': 400.0}),
        'net': ('纯网络', {'mode': 'net'}),
    }


def load_problems(verbose=True):
    """返回 [(文件名, FEN, 正解首着, 总着数), ...]"""
    if not os.path.isdir(ENDGAME_DIR):
        print(f'[错误] 找不到目录: {ENDGAME_DIR}')
        return []

    items, no_fen, no_move = [], 0, 0
    for name in sorted(os.listdir(ENDGAME_DIR)):
        if not name.lower().endswith('.txt'):
            continue
        path = os.path.join(ENDGAME_DIR, name)
        try:
            with open(path, encoding='utf-8', errors='replace') as f:
                txt = f.read()
        except OSError:
            continue
        fm = FEN_RE.search(txt)
        if not fm:
            no_fen += 1
            continue
        moves = ICCS_RE.findall(txt)
        if not moves:
            no_move += 1
            continue
        items.append((name, fm.group(1).strip(), moves[0], len(moves)))

    if verbose:
        print(f'[排局库] {ENDGAME_DIR}')
        print(f'[排局库] 可解析 {len(items)} 题'
              + (f' (缺 FEN {no_fen})' if no_fen else '')
              + (f' (缺着法 {no_move})' if no_move else ''))
    return items


def bench_one(fen, key, cfg):
    """返回 True=走对正解首着 / False=走错 / None=局面或配置不可用。"""
    try:
        b = Board()
        b.load_fen(fen)
    except Exception:
        return None
    try:
        if cfg.get('mode') == 'gpu_hybrid':
            # 只有装了 torch 才可用; 没装就让该配置整体判为不可用
            from gpu_player import GpuHybridAI
            ai = GpuHybridAI('model/weights.npz', level='normal',
                             max_depth=cfg['max_depth'],
                             time_ms=cfg['time_ms'],
                             policy_weight=cfg.get('policy_weight', 400.0))
        else:
            ai = make_player(dict(cfg))
    except Exception:
        return None
    ai.opening_book = {}
    mv = ai.choose_move(b)
    return mv is not None and mv.uci() == key


def main():
    ap = argparse.ArgumentParser(
        description='古谱排局回归测试: 正解首着命中率')
    ap.add_argument('--sample', type=int, default=120,
                    help='随机抽多少题(默认 120); 用 --all 跑全量')
    ap.add_argument('--all', action='store_true', help='跑全部题目')
    ap.add_argument('--time-ms', type=int, default=400,
                    help='每步思考时间(默认 400ms)')
    ap.add_argument('--seed', type=int, default=2026,
                    help='抽样种子(默认 2026), 固定后结果可复现、可横向对比')
    ap.add_argument('--modes', default='search-normal,search-hard,hybrid-hard,net',
                    help='逗号分隔; 可选: ' +
                         ','.join(build_configs(0).keys()))
    args = ap.parse_args()

    items = load_problems()
    if not items:
        return 1

    if args.all:
        sample = items
        how = f'全量 {len(sample)} 题'
    else:
        rng = random.Random(args.seed)
        k = min(args.sample, len(items))
        sample = rng.sample(items, k)
        how = f'随机 {len(sample)} 题 (seed={args.seed})'

    avg_len = sum(n for *_x, n in sample) / len(sample)
    print(f'[排局库] 抽样: {how}, 平均正解长度 {avg_len:.1f} 着, '
          f'每题 {args.time_ms}ms')
    print('=' * 78)

    reg = build_configs(args.time_ms)
    names = [m.strip() for m in args.modes.split(',') if m.strip()]
    unknown = [m for m in names if m not in reg]
    if unknown:
        print(f'[错误] 未知配置: {unknown}; 可选: {list(reg)}')
        return 1

    print(f'  {"配置":24s} {"命中":>10s} {"命中率":>8s} {"用时":>8s}')
    print('-' * 78)
    results = {}
    for key in names:
        label, cfg = reg[key]
        hit = bad = 0
        t0 = time.time()
        for i, (_name, fen, mv_key, _n) in enumerate(sample, 1):
            r = bench_one(fen, mv_key, cfg)
            if r is None:
                bad += 1
            elif r:
                hit += 1
            if not args.all and i % 40 == 0:
                print(f'      ... {label} {i}/{len(sample)}',
                      end='\r', flush=True)
        dt = time.time() - t0
        valid = len(sample) - bad
        rate = hit / valid * 100 if valid else 0.0
        results[key] = rate
        print(f'  {label:24s} {hit:4d}/{valid:<5d} {rate:7.1f}% {dt:7.0f}s'
              + (f'  [载入失败 {bad}]' if bad else ''))

    print('=' * 78)
    best = max(results, key=results.get)
    print(f'  最高: {reg[best][0]} = {results[best]:.1f}%'
          f'   (这是保守下界, 见文件头说明)')

    # 便于脚本化调用: 最后一行输出机器可读的结果
    print('RESULT ' + ' '.join(f'{k}={v:.1f}' for k, v in results.items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
