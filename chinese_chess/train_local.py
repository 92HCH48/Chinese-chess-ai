# -*- coding: utf-8 -*-
"""
本地一键训练 pipeline:
  1. 生成蒸馏数据（强引擎自对弈，增量追加）
  2. 训练策略-价值网络
  3. 自动评估棋力（vs 纯搜索引擎）
  4. 输出训练报告

用法:
  快速模式(推荐): python train_local.py
  加大数据量:     python train_local.py --games 100
  指定教师强度:   python train_local.py --teacher-time 300
"""

import os
import sys
import time
import json
import argparse
import numpy as np

# 确保当前目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from board import Board, Move, RED, BLACK
from ai import ChessAI
from encode import board_to_tensor, move_target_index
from network import PolicyValueNet, HIDDEN1, HIDDEN2
from conv_network import ConvPolicyValueNet
from player import NetPlayer, HybridAI


def generate_distill_data(n_games, teacher_time_ms=200, plies=80,
                          data_dir='data', start_seed=100,
                          opening_random=8, mid_random=0.10):
    """用强引擎自对弈生成蒸馏数据（增量追加）"""
    os.makedirs(data_dir, exist_ok=True)

    existing_file = os.path.join(data_dir, 'all_distill.npz')
    existing_X, existing_P, existing_V = [], [], []
    if os.path.exists(existing_file):
        old = np.load(existing_file)
        existing_X = list(old['X'])
        existing_P = list(old['policy'])
        existing_V = list(old['value'])
        print(f"[数据] 已有 {len(existing_X)} 条历史数据，将增量追加")

    new_count = 0
    all_X, all_P, all_V = list(existing_X), list(existing_P), list(existing_V)

    for g in range(n_games):
        board = Board()
        # 教师引擎
        ai = ChessAI('normal')
        ai.time_ms = teacher_time_ms

        rng = np.random.default_rng(start_seed + g)

        for ply in range(plies):
            legal = board.gen_legal_moves()
            if not legal:
                break

            tensor = board_to_tensor(board)

            # 获取教师评估
            teacher_move = ai.choose_move(board)
            teacher_score = getattr(ai, 'last_score', 0)
            target_idx = move_target_index(teacher_move) if teacher_move else 0
            value_label = np.tanh(teacher_score / 600.0)
            # 注意: ai.last_score 本来就是**当前走子方**视角(negamax 约定),
            # 与 generate_data.py / player.VALUE_SCALE 一致, 不能再翻一次 ——
            # 原来翻成红方视角后, torch_hybrid_player 把"走子方视角"的手工
            # 评估和它混在一起, 黑方走子的每一层符号都是反的。

            all_X.append(tensor)
            all_P.append(target_idx)
            all_V.append(value_label)
            new_count += 1

            # 实际走子：开局阶段加入随机性，中盘用教师走法
            if ply < opening_random:
                move = legal[rng.integers(len(legal))]
            elif rng.random() < mid_random:
                move = legal[rng.integers(len(legal))]
            else:
                move = teacher_move

            board.make_move(move)

        if (g + 1) % 5 == 0 or g == n_games - 1:
            print(f"[数据] 完成 {g+1}/{n_games} 局，新增 {new_count} 条样本", flush=True)

    # 保存合并数据
    X = np.array(all_X, dtype=np.float32)
    P = np.array(all_P, dtype=np.int64)
    V = np.array(all_V, dtype=np.float32)

    # 打乱
    idx = np.random.permutation(len(X))
    X, P, V = X[idx], P[idx], V[idx]

    np.savez_compressed(existing_file, X=X, policy=P, value=V)
    print(f"[数据] 总计 {len(X)} 条样本已保存到 {existing_file}")
    return existing_file


def prune_data(data_path, max_samples=50000):
    """数据超过上限时，只保留最新的 max_samples 条"""
    if not os.path.exists(data_path):
        return
    data = np.load(data_path)
    X, P, V = data['X'], data['policy'], data['value']
    if len(X) > max_samples:
        keep = len(X) - max_samples
        X, P, V = X[keep:], P[keep:], V[keep:]
        np.savez_compressed(data_path, X=X, policy=P, value=V)
        print(f"[清理] 数据超过上限，保留最新 {max_samples} 条"
              f"（删掉最旧 {len(data['X']) - max_samples} 条）")


def train_network(data_path, model_dir='model', net_type='fc',
                  epochs=50, batch_size=128, lr=0.001, h1=HIDDEN1, h2=HIDDEN2):
    """训练策略-价值网络"""
    os.makedirs(model_dir, exist_ok=True)

    data = np.load(data_path)
    X, P, V = data['X'], data['policy'], data['value']
    n = len(X)

    # 80/20 划分
    rng = np.random.default_rng(42)
    idx = rng.permutation(n)
    n_val = max(1, int(n * 0.2))
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    if net_type == 'conv':
        net = ConvPolicyValueNet(seed=0)
    else:
        net = PolicyValueNet(h1=h1, h2=h2, seed=0)

    # 如果有旧权重，加载作为起点（继续训练）
    weight_path = os.path.join(model_dir, 'weights.npz')
    start_epoch = 0
    if os.path.exists(weight_path):
        try:
            net.load(weight_path)
            print(f"[训练] 加载已有权重，继续训练")
        except Exception:
            print(f"[训练] 未找到兼容旧权重，从头训练")

    curve = {'epoch': [], 'train_loss': [], 'policy_loss': [],
             'value_loss': [], 'val_policy_acc': [], 'val_value_mae': []}

    # 加载已有曲线
    curve_path = os.path.join(model_dir, 'curve.json')
    if os.path.exists(curve_path):
        try:
            with open(curve_path) as f:
                curve = json.load(f)
            start_epoch = curve['epoch'][-1] if curve['epoch'] else 0
        except:
            pass

    X_train, X_val = X[train_idx], X[val_idx]
    P_train, P_val = P[train_idx], P[val_idx]
    V_train, V_val = V[train_idx], V[val_idx]

    if net_type == 'fc':
        X_train = X_train.reshape(len(X_train), -1)
        X_val = X_val.reshape(len(X_val), -1)

    print(f"[训练] 训练集 {len(train_idx)} / 验证集 {len(val_idx)} | "
          f"网络: {net_type} | 学习率: {lr} | 训练 {epochs} 轮")

    best_val_acc = max(curve.get('val_policy_acc', [0]) + [0])

    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(train_idx))
        losses, plosses, vlosses = [], [], []

        for s in range(0, len(perm), batch_size):
            bi = perm[s:s + batch_size]
            loss, ploss, vloss, grads = net.loss_and_grads(
                X_train[bi], P_train[bi], V_train[bi])
            net.apply_adam(grads, lr=lr)
            losses.append(loss)
            plosses.append(ploss)
            vlosses.append(vloss)

        # 验证
        if net_type == 'conv':
            _, probs, pred_v, _ = net.forward(X_val)
        else:
            X_flat = X_val.reshape(len(X_val), -1) if X_val.ndim > 2 else X_val
            _, probs, pred_v, _ = net.forward(X_flat)

        val_acc = float((probs.argmax(axis=1) == P_val).mean())
        val_mae = float(np.abs(pred_v - V_val).mean())

        epoch_num = start_epoch + ep
        curve['epoch'].append(epoch_num)
        curve['train_loss'].append(float(np.mean(losses)))
        curve['policy_loss'].append(float(np.mean(plosses)))
        curve['value_loss'].append(float(np.mean(vlosses)))
        curve['val_policy_acc'].append(val_acc)
        curve['val_value_mae'].append(val_mae)

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            marker = " ★最佳"
            net.save(weight_path)

        print(f"  epoch {epoch_num:3d}  loss {np.mean(losses):.4f} "
              f"(p {np.mean(plosses):.4f}/v {np.mean(vlosses):.4f}) "
              f"val策略命中 {val_acc:.3f}{marker}  val价值MAE {val_mae:.3f}")

    with open(curve_path, 'w') as f:
        json.dump(curve, f, ensure_ascii=False, indent=2)

    print(f"[训练] 完成! 最佳验证命中率: {best_val_acc:.3f}")
    print(f"[训练] 权重: {weight_path}")
    return weight_path


def evaluate(net_path, n_games=10, time_ms=100):
    """评估网络棋力 vs 纯搜索引擎"""
    from player import NetPlayer, ChessAI

    net_player = NetPlayer(net_path)
    ai_player = ChessAI('normal')
    ai_player.time_ms = time_ms

    wins = draws = losses = 0

    for g in range(n_games):
        board = Board()
        ai_player_copy = ChessAI('normal')
        ai_player_copy.time_ms = time_ms

        for ply in range(200):
            # 三次重复判和: 以前靠 200 手循环兜底, 会把死循环记成"和棋"
            if board.is_draw():
                draws += 1
                break
            legal = board.gen_legal_moves()
            if not legal:
                # 黑方无子可走 => 黑方被将杀/困毙 => 红方(网络)赢。
                # 原来这里写的是 losses += 1, 把将杀记成了败局 —— 这是整条
                # CPU 流水线唯一的棋力指标, 而且是反的。
                if board.side == BLACK:
                    wins += 1
                else:
                    losses += 1
                break

            if board.side == RED:
                move = net_player.choose_move(board)
            else:
                move = ai_player_copy.choose_move(board)

            if move is None:
                if board.side == RED:
                    losses += 1
                else:
                    wins += 1
                break

            board.make_move(move)
        else:
            draws += 1

        result = "网络胜" if (board.side == BLACK and not board.gen_legal_moves()) else \
                 ("搜索胜" if (board.side == RED and not board.gen_legal_moves()) else "和棋")
        print(f"  对局 {g+1}: {result}")

    total = wins + draws + losses
    win_rate = (wins + 0.5 * draws) / total * 100 if total > 0 else 0
    print(f"\n[评估] 网络 vs 搜索引擎: "
          f"胜{wins} 和{draws} 负{losses} | 胜率 {win_rate:.0f}%")

    return {'wins': wins, 'draws': draws, 'losses': losses, 'win_rate': win_rate}


def main():
    parser = argparse.ArgumentParser(description='中国象棋AI本地训练')
    parser.add_argument('--games', type=int, default=20,
                        help='本轮生成对局数 (默认20)')
    parser.add_argument('--teacher-time', type=int, default=200,
                        help='教师引擎每步思考时间ms (默认200)')
    parser.add_argument('--epochs', type=int, default=30,
                        help='训练轮数 (默认30)')
    parser.add_argument('--net', choices=['fc', 'conv'], default='fc',
                        help='网络类型 (默认fc)')
    parser.add_argument('--eval-games', type=int, default=10,
                        help='评估对局数 (默认10)')
    parser.add_argument('--max-data', type=int, default=50000,
                        help='数据上限（超过自动清理最旧的）')
    parser.add_argument('--skip-generate', action='store_true',
                        help='跳过数据生成，仅训练')
    parser.add_argument('--skip-eval', action='store_true',
                        help='跳过评估')
    args = parser.parse_args()

    print("=" * 60)
    print("  中国象棋 AI · 本地训练流水线")
    print("=" * 60)
    t_start = time.time()

    # Step 1: 生成数据
    if not args.skip_generate:
        print(f"\n{'='*40}")
        print(f"Step 1: 生成蒸馏数据 ({args.games}局, 教师{args.teacher_time}ms)")
        print(f"{'='*40}")
        data_path = generate_distill_data(
            args.games, teacher_time_ms=args.teacher_time,
            data_dir='data')
        prune_data(data_path, max_samples=args.max_data)
    else:
        data_path = 'data/all_distill.npz'
        if not os.path.exists(data_path):
            data_path = 'data/distill.npz'
        if not os.path.exists(data_path):
            print("错误: 未找到数据文件，请先运行不带 --skip-generate 的训练")
            return

    # Step 2: 训练
    print(f"\n{'='*40}")
    print(f"Step 2: 训练网络 ({args.net}, {args.epochs}轮)")
    print(f"{'='*40}")
    weight_path = train_network(data_path, model_dir='model',
                                net_type=args.net, epochs=args.epochs)

    # Step 3: 评估
    if not args.skip_eval:
        print(f"\n{'='*40}")
        print(f"Step 3: 评估棋力 ({args.eval_games}局)")
        print(f"{'='*40}")
        result = evaluate(weight_path, n_games=args.eval_games)

        # 保存评估结果
        eval_log_path = 'model/eval_history.json'
        history = []
        if os.path.exists(eval_log_path):
            with open(eval_log_path) as f:
                history = json.load(f)
        history.append({
            'time': time.strftime('%Y-%m-%d %H:%M'),
            'games': args.games,
            'epochs': args.epochs,
            'net_type': args.net,
            **result
        })
        with open(eval_log_path, 'w') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  全部完成! 总用时 {elapsed:.0f}秒")
    print(f"  权重: {weight_path}")
    print(f"  运行 python main.py 开始对弈")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
