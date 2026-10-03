# -*- coding: utf-8 -*-
"""训练策略-价值网络。读取 generate_data 产出的 npz, 输出权重与训练曲线。"""

import json
import os
import time

import numpy as np

from network import PolicyValueNet
from conv_network import ConvPolicyValueNet
from encode import N_PLANES, HEIGHT, WIDTH
from encode import INPUT_SIZE


def load_dataset(path):
    d = np.load(path)
    X = d['X'].astype(np.float32)
    if X.ndim == 2:  # 兼容已压平的旧数据
        X = X.reshape(len(X), N_PLANES, HEIGHT, WIDTH)
    P = d['policy'].astype(np.int64)
    V = d['value'].astype(np.float32)
    return X, P, V


def train(data_path, weights_path='model/weights.npz',
          curve_path='model/curve.json',
          epochs=30, batch_size=64, lr=1e-3, value_weight=1.0,
          val_ratio=0.1, h1=384, h2=192, net_type='fc', seed=0):
    X, P, V = load_dataset(data_path)
    if net_type == 'fc':
        X = X.reshape(len(X), -1)
    n = len(X)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(n * val_ratio))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    if len(train_idx) == 0:
        train_idx = val_idx  # 样本太少时全部用于训练

    if net_type == 'conv':
        net = ConvPolicyValueNet(seed=seed)
    else:
        net = PolicyValueNet(h1=h1, h2=h2, seed=seed)
    curve = {'epoch': [], 'train_loss': [], 'policy_loss': [],
             'value_loss': [], 'val_policy_acc': [], 'val_value_mae': []}

    for ep in range(1, epochs + 1):
        perm = rng.permutation(train_idx)
        losses, plosses, vlosses = [], [], []
        for s in range(0, len(perm), batch_size):
            bi = perm[s:s + batch_size]
            loss, ploss, vloss, grads = net.loss_and_grads(
                X[bi], P[bi], V[bi], value_weight)
            net.apply_adam(grads, lr=lr)
            losses.append(loss)
            plosses.append(ploss)
            vlosses.append(vloss)

        # 验证: 策略命中率 + 价值平均绝对误差
        _, probs, pred_v, _ = net.forward(X[val_idx])
        val_acc = float((probs.argmax(axis=1) == P[val_idx]).mean())
        val_mae = float(np.abs(pred_v - V[val_idx]).mean())

        curve['epoch'].append(ep)
        curve['train_loss'].append(float(np.mean(losses)))
        curve['policy_loss'].append(float(np.mean(plosses)))
        curve['value_loss'].append(float(np.mean(vlosses)))
        curve['val_policy_acc'].append(val_acc)
        curve['val_value_mae'].append(val_mae)
        print(f'epoch {ep:2d}  loss {np.mean(losses):.4f} '
              f'(p {np.mean(plosses):.4f}/v {np.mean(vlosses):.4f}) '
              f'val策略命中 {val_acc:.3f}  val价值MAE {val_mae:.3f}')

    os.makedirs(os.path.dirname(weights_path) or '.', exist_ok=True)
    net.save(weights_path)
    with open(curve_path, 'w', encoding='utf-8') as f:
        json.dump(curve, f, ensure_ascii=False, indent=2)
    print(f'权重已保存 {weights_path}; 曲线 {curve_path}')
    return net, curve


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/distill.npz')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--h1', type=int, default=384)
    ap.add_argument('--h2', type=int, default=192)
    ap.add_argument('--net', dest='net_type', default='fc',
                    choices=['fc', 'conv'])
    args = ap.parse_args()
    train(args.data, epochs=args.epochs, batch_size=args.batch_size,
          lr=args.lr, h1=args.h1, h2=args.h2, net_type=args.net_type)
