# -*- coding: utf-8 -*-
"""
自对弈强化学习训练器:
  1. 当前网络与自己对弈 N 局（带探索噪声）
  2. 用对局产生的 (局面, 走子, 胜负) 训练网络
  3. 重复 1-2，网络越来越强

与 train_local.py 的区别:
  - 不用外部引擎当老师，网络自己产生经验
  - 每轮自对弈后重训，逐步迭代
  - 支持从已有权重继续训练（冷启动更快）
"""

import os
import sys
import time
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from board import Board, Move, RED, BLACK
from ai import ChessAI  # 仅用于最终评估对比
from encode import board_to_tensor, move_target_index
from network import PolicyValueNet, HIDDEN1, HIDDEN2
from conv_network import ConvPolicyValueNet


def play_self_games(net, n_games, plies=80, exploration=0.15,
                    start_seed=1000, side='random'):
    """网络与自己对弈，返回 (X, P, V) 样本。
    exploration: 每步有 15% 概率走随机合法走法（增加多样性）"""
    X_list, P_list, V_list = [], [], []

    for g in range(n_games):
        board = Board()
        rng = np.random.default_rng(start_seed + g)
        # 网络预测结果缓存（避免重复推理）
        prob_cache = {}

        def get_probs(b):
            key = b.to_fen()
            if key not in prob_cache:
                tensor = board_to_tensor(b)
                if hasattr(net, 'h1') or isinstance(net, PolicyValueNet):
                    flat = tensor.reshape(1, -1)
                else:
                    flat = tensor
                probs, value = net.predict(flat.reshape(-1) if flat.ndim > 1 else flat)
                prob_cache[key] = (probs, float(value))
            return prob_cache[key]

        moves_record = []  # [(tensor, target_idx, value_sign)]
        game_over = False

        for ply in range(plies):
            legal = board.gen_legal_moves()
            if not legal:
                game_over = True
                break

            probs, value = get_probs(board)
            tensor = board_to_tensor(board).copy()

            # 选择走法：最大概率 or 探索随机
            if rng.random() < exploration:
                chosen = legal[rng.integers(len(legal))]
            else:
                # 在合法走法中选网络概率最高的
                best_move = None
                best_prob = -1
                for m in legal:
                    idx = m.tr * 9 + m.tc
                    p = float(probs[idx]) if idx < len(probs) else 0
                    if p > best_prob:
                        best_prob = p
                        best_move = m
                chosen = best_move if best_move else legal[0]

            target_idx = move_target_index(chosen)
            moves_record.append((tensor, target_idx))
            board.make_move(chosen)
            # 三次重复判和: game_over 保持 False, 下面的标注逻辑会按和棋(0)处理
            if board.is_draw():
                break

        # 用最终局面价值标注所有步
        if game_over:
            # 无子可走：当前走子方输
            final_value = -1.0  # 对当前走子方不利
        else:
            # 超过步数：和棋
            final_value = 0.0

        # 反向标注：从最终价值推导每步的标签
        # 当前走子方视角：如果最终红赢，红方步的 value=1，黑方步的 value=-1
        for i, (tensor, target_idx) in enumerate(moves_record):
            # 第 i 步是第 i 个走子方走的
            side_at_step = RED if i % 2 == 0 else BLACK
            if game_over:
                # 无子可走的一方输
                loser = board.side  # 当前是 loser（无法走子）
                winner = BLACK if loser == RED else RED
                step_value = 1.0 if side_at_step == winner else -1.0
            else:
                step_value = 0.0  # 和棋

            X_list.append(tensor)
            P_list.append(target_idx)
            V_list.append(step_value)

    return np.array(X_list), np.array(P_list, dtype=np.int64), np.array(V_list, dtype=np.float32)


def self_play_train(model_dir='model', data_dir='data',
                    net_type='fc', h1=HIDDEN1, h2=HIDDEN2,
                    rounds=10, games_per_round=10,
                    train_epochs=10, exploration=0.15,
                    lr=0.001, batch_size=64):
    """主训练循环: 自对弈 → 训练 → 重复"""
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    # 创建或加载网络
    if net_type == 'conv':
        net = ConvPolicyValueNet()
    else:
        net = PolicyValueNet(h1=h1, h2=h2, seed=0)

    weight_path = os.path.join(model_dir, 'weights_self.npz')
    curve_path = os.path.join(model_dir, 'self_play_curve.json')

    # 加载已有权重（继续训练）
    start_round = 0
    if os.path.exists(weight_path):
        try:
            net.load(weight_path)
            print(f"[自对弈] 加载已有权重，继续训练")
            if os.path.exists(curve_path):
                with open(curve_path) as f:
                    curve = json.load(f)
                rounds_done = curve.get('round', 0)
                # curve['round'] 是每轮记录的列表, 取最后一轮编号
                if isinstance(rounds_done, list):
                    start_round = rounds_done[-1] if rounds_done else 0
                else:
                    start_round = rounds_done
        except Exception as e:
            print(f"[自对弈] 未加载旧权重: {e}")

    # 也可以加载监督预训练权重作为更好的起点
    pretrained = os.path.join(model_dir, 'weights.npz')
    if not os.path.exists(weight_path) and os.path.exists(pretrained):
        try:
            net.load(pretrained)
            print(f"[自对弈] 加载预训练权重作为起点（加速收敛）")
        except:
            pass

    all_X, all_P, all_V = [], [], []
    curve = {'round': [], 'val_policy_acc': [], 'val_value_mae': [],
             'games_played': [], 'train_loss': []}

    total_games = 0
    for r in range(1, rounds + 1):
        round_num = start_round + r
        t0 = time.time()

        # Step 1: 自对弈
        print(f"\n{'='*50}")
        print(f"Round {round_num}/{start_round + rounds}: 自对弈 {games_per_round} 局")
        print(f"{'='*50}")

        X_new, P_new, V_new = play_self_games(
            net, games_per_round, plies=80,
            exploration=exploration,
            start_seed=round_num * 100)

        total_games += games_per_round
        all_X.append(X_new)
        all_P.append(P_new)
        all_V.append(V_new)

        # 合并所有历史数据训练
        X_all = np.concatenate(all_X)
        P_all = np.concatenate(all_P)
        V_all = np.concatenate(all_V)

        print(f"[数据] 累计 {len(X_all)} 条样本")

        # Step 2: 训练
        print(f"[训练] {train_epochs} 轮 ...")
        rng = np.random.default_rng(round_num)
        n = len(X_all)
        idx = rng.permutation(n)
        n_val = max(1, int(n * 0.15))
        val_idx, train_idx = idx[:n_val], idx[n_val:]

        if net_type == 'fc':
            X_train = X_all[train_idx].reshape(len(train_idx), -1)
            X_val = X_all[val_idx].reshape(len(val_idx), -1)
        else:
            X_train = X_all[train_idx]
            X_val = X_all[val_idx]
        P_train, P_val = P_all[train_idx], P_all[val_idx]
        V_train, V_val = V_all[train_idx], V_all[val_idx]

        epoch_losses = []
        for ep in range(train_epochs):
            perm = rng.permutation(len(train_idx))
            losses = []
            for s in range(0, len(perm), batch_size):
                bi = perm[s:s + batch_size]
                loss, ploss, vloss, grads = net.loss_and_grads(
                    X_train[bi], P_train[bi], V_train[bi])
                net.apply_adam(grads, lr=lr)
                losses.append(loss)
            epoch_losses.append(np.mean(losses))

        # 验证
        if net_type == 'fc':
            _, probs, pred_v, _ = net.forward(X_val)
        else:
            _, probs, pred_v, _ = net.forward(X_val)
        val_acc = float((probs.argmax(axis=1) == P_val).mean())
        val_mae = float(np.abs(pred_v - V_val).mean())
        avg_loss = float(np.mean(epoch_losses))

        curve['round'].append(round_num)
        curve['val_policy_acc'].append(val_acc)
        curve['val_value_mae'].append(val_mae)
        curve['games_played'].append(total_games)
        curve['train_loss'].append(avg_loss)

        elapsed = time.time() - t0
        print(f"[结果] val策略命中 {val_acc:.3f} | val价值MAE {val_mae:.3f} | "
              f"损失 {avg_loss:.4f} | 用时 {elapsed:.0f}s")

        # 保存
        net.save(weight_path)
        with open(curve_path, 'w') as f:
            json.dump(curve, f, ensure_ascii=False, indent=2)
        print(f"[保存] 权重已更新 → {weight_path}")

    print(f"\n{'='*50}")
    print(f"  自对弈训练完成!")
    print(f"  总对局: {total_games}")
    print(f"  总样本: {len(np.concatenate(all_X))}")
    print(f"  权重: {weight_path}")
    print(f"{'='*50}")
    return weight_path


def main():
    ap = argparse.ArgumentParser(description='自对弈强化学习训练')
    ap.add_argument('--rounds', type=int, default=10, help='自对弈轮数')
    ap.add_argument('--games', type=int, default=10, help='每轮自对弈局数')
    ap.add_argument('--epochs', type=int, default=10, help='每轮训练轮数')
    ap.add_argument('--net', choices=['fc', 'conv'], default='fc')
    ap.add_argument('--exploration', type=float, default=0.15,
                    help='探索概率 (0=纯贪心, 0.3=强探索)')
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--no-pretrain', action='store_true',
                    help='不使用预训练权重，从零开始')
    args = ap.parse_args()

    print("=" * 50)
    print("  中国象棋 AI · 自对弈强化学习")
    print("=" * 50)
    print(f"  轮数: {args.rounds}")
    print(f"  每轮对局: {args.games}")
    print(f"  每轮训练: {args.epochs} epochs")
    print(f"  探索率: {args.exploration}")
    print(f"  网络: {args.net}")
    if args.no_pretrain:
        print("  从零开始（不用预训练权重）")
    print("=" * 50)

    if args.no_pretrain:
        # 临时重命名预训练权重避免加载
        pretrained = 'model/weights.npz'
        backup = 'model/weights.npz.bak'
        if os.path.exists(pretrained):
            os.rename(pretrained, backup)

    t0 = time.time()
    self_play_train(
        rounds=args.rounds,
        games_per_round=args.games,
        train_epochs=args.epochs,
        net_type=args.net,
        exploration=args.exploration,
        lr=args.lr,
        batch_size=args.batch_size)
    elapsed = time.time() - t0

    if args.no_pretrain:
        # 恢复
        if os.path.exists('model/weights.npz.bak'):
            os.rename('model/weights.npz.bak', 'model/weights.npz')

    print(f"\n总用时: {elapsed:.0f} 秒")


if __name__ == '__main__':
    main()
