# -*- coding: utf-8 -*-
"""
棋谱学习器 (纯 CPU numpy 版): 用大师棋谱训练策略网络
用法: python kifu_train.py
      python kifu_train.py --kifu-dir kifu --epochs 100
"""

import os
import sys
import time
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kifu_parser import build_dataset_from_folder
from network import PolicyValueNet
from conv_network import ConvPolicyValueNet


def train_on_kifu(samples, epochs=100, batch_size=64, lr=0.001,
                  model_dir='model', net_type='fc', val_split=0.1):
    os.makedirs(model_dir, exist_ok=True)
    if len(samples) == 0:
        print("[棋谱训练] 没有样本！")
        return None

    # 样本: [(tensor(15,10,9), target_idx)]
    X = np.array([s[0] for s in samples], dtype=np.float32)
    P = np.array([s[1] for s in samples], dtype=np.int64)
    n = len(X)

    # FC 需要展平
    if net_type == 'fc':
        X = X.reshape(n, -1)

    rng = np.random.default_rng(42)
    idx = rng.permutation(n)
    n_val = max(1, int(n * val_split))
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    X_train, X_val = X[train_idx], X[val_idx]
    P_train, P_val = P[train_idx], P[val_idx]

    # 棋谱只有走法标签，没有胜负标签；value 用 0 占位（只训练策略头）
    V_train = np.zeros(len(train_idx), dtype=np.float32)
    V_val = np.zeros(len(val_idx), dtype=np.float32)

    # 网络：权重直接读写主模型，棋谱学习成果立即可用于对弈
    if net_type == 'conv':
        net = ConvPolicyValueNet(seed=0)
        weight_path = os.path.join(model_dir, 'weights_conv.npz')
        curve_path = os.path.join(model_dir, 'kifu_conv_curve.json')
    else:
        net = PolicyValueNet(seed=0)
        weight_path = os.path.join(model_dir, 'weights.npz')
        curve_path = os.path.join(model_dir, 'kifu_curve.json')

    # 加载旧权重继续
    if os.path.exists(weight_path):
        try:
            net.load(weight_path)
            print("[棋谱] 加载旧权重继续训练")
        except Exception:
            pass

    curve = {'epoch': [], 'train_loss': [], 'val_acc': []}
    if os.path.exists(curve_path):
        with open(curve_path) as f:
            curve = json.load(f)
    start_epoch = curve['epoch'][-1] if curve['epoch'] else 0
    best_acc = max(curve.get('val_acc', [0]) + [0])

    n_train = len(train_idx)
    print(f"[棋谱] 训练 {n_train} / 验证 {len(val_idx)} | {epochs} epochs")

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        losses = []
        for s in range(0, n_train, batch_size):
            bi = perm[s:s + batch_size]
            # value 权重设为0，只学策略
            loss, ploss, vloss, grads = net.loss_and_grads(
                X_train[bi], P_train[bi], V_train[bi],
                value_weight=0.0)
            net.apply_adam(grads, lr=lr)
            losses.append(ploss)

        # 验证策略命中率
        _, probs, _, _ = net.forward(X_val)
        val_acc = float((probs.argmax(axis=1) == P_val).mean())
        avg_loss = float(np.mean(losses))
        epoch_num = start_epoch + ep

        curve['epoch'].append(epoch_num)
        curve['train_loss'].append(avg_loss)
        curve['val_acc'].append(val_acc)

        marker = ""
        if val_acc > best_acc:
            best_acc = val_acc
            marker = " ★"
            net.save(weight_path)

        print(f"  ep {epoch_num:4d}  policy_loss {avg_loss:.4f}  "
              f"val_acc {val_acc:.3f}{marker}", flush=True)

    with open(curve_path, 'w') as f:
        json.dump(curve, f, indent=2)
    print(f"[棋谱] 完成! 最佳 val_acc {best_acc:.3f} | {weight_path}")
    return weight_path


def main():
    ap = argparse.ArgumentParser(description='棋谱学习 (CPU)')
    ap.add_argument('--kifu-dir', default='kifu')
    ap.add_argument('--net', choices=['fc', 'conv'], default='fc')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--max-games', type=int, default=0)
    args = ap.parse_args()

    print("=" * 50)
    print("  棋谱学习 (纯 CPU)")
    print("=" * 50)

    samples = build_dataset_from_folder(
        args.kifu_dir,
        max_games=args.max_games if args.max_games > 0 else None)
    if not samples:
        print("没有棋谱！把 .txt 棋谱放到 kifu/ 目录")
        return

    t0 = time.time()
    train_on_kifu(samples, epochs=args.epochs,
                  batch_size=args.batch_size, lr=args.lr,
                  net_type=args.net)
    print(f"\n总用时 {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
