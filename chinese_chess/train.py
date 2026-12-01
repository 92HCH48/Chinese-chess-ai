# -*- coding: utf-8 -*-
"""
训练策略-价值网络。读取 generate_data.py 产出的 npz, 输出权重与训练曲线。

相对早期版本的四处修正(见 改进建议.md 第九节):
  1. 默认宽度统一为 network.HIDDEN1/HIDDEN2 = 256/128。以前默认 384/192, 而
     player.load_net / gpu_player 期望 256/128, 于是按 README 跑一次就会写出
     一个让 GPU 模式崩掉的 weights.npz。
  2. 验证集**按对局**切分(dataset 里的 group), 不再按样本随机切分。
  3. 命中率**只统计合法着法**(dataset 里的 legal 掩码), 与引擎实际用法一致。
  4. 支持**镜像增广** c -> 8-c(精确对称, 已实测), 并用 uint8 存 X 省内存。
"""

import json
import os
import time

import numpy as np

from network import PolicyValueNet, HIDDEN1, HIDDEN2
from conv_network import ConvPolicyValueNet
from encode import N_PLANES, HEIGHT, WIDTH
from encode import INPUT_SIZE, mirror_batch
from metrics import masked_accuracy, masked_topk, split_by_game


def load_dataset(path):
    """返回 (X_uint8, P, V, M, G)。legal/group 缺失时自动补默认值
    (兼容旧格式的 npz)。"""
    d = np.load(path)
    X = d['X']
    if X.ndim == 2:  # 兼容已压平的旧数据
        X = X.reshape(len(X), N_PLANES, HEIGHT, WIDTH)
    if X.dtype != np.uint8:
        X = X.astype(np.uint8)
    P = d['policy'].astype(np.int64)
    V = d['value'].astype(np.float32)
    if 'legal' in d.files:
        M = d['legal'].astype(np.uint8)
    else:
        M = np.ones((len(P), 90), dtype=np.uint8)
    if 'group' in d.files:
        G = d['group'].astype(np.int32)
    else:
        G = np.arange(len(P), dtype=np.int32)   # 每个样本当成独立一局
    return X, P, V, M, G


def train(data_path, weights_path='model/weights.npz',
          curve_path='model/curve.json',
          epochs=30, batch_size=128, lr=1e-3, value_weight=1.0,
          val_ratio=0.1, h1=HIDDEN1, h2=HIDDEN2, net_type='fc', seed=0,
          augment=True):
    X, P, V, M, G = load_dataset(data_path)
    n = len(X)
    train_idx, val_idx = split_by_game(G, val_ratio, seed)

    if net_type == 'conv':
        net = ConvPolicyValueNet(seed=seed)
    else:
        net = PolicyValueNet(h1=h1, h2=h2, seed=seed)

    X_train, P_train, V_train = X[train_idx], P[train_idx], V[train_idx]
    X_val, P_val, V_val, M_val = X[val_idx], P[val_idx], V[val_idx], M[val_idx]
    Xv = X_val.reshape(len(val_idx), -1).astype(np.float32)
    if net_type == 'conv':
        Xv = Xv.reshape(len(val_idx), N_PLANES, HEIGHT, WIDTH)

    rng = np.random.default_rng(seed)
    curve = {'epoch': [], 'train_loss': [], 'policy_loss': [],
             'value_loss': [], 'val_policy_acc': [],
             'val_policy_acc_masked': [], 'val_policy_top3_masked': [],
             'val_value_mae': []}
    best = 0.0

    print(f'[训练] 样本 {n} | 训练 {len(train_idx)} 验证 {len(val_idx)} '
          f'({len(np.unique(G))} 局) | {net_type} h1={h1} h2={h2} '
          f'value_weight={value_weight} 镜像增广={"开" if augment else "关"}',
          flush=True)

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        perm = rng.permutation(len(train_idx))
        losses, plosses, vlosses = [], [], []
        for s in range(0, len(perm), batch_size):
            bi = perm[s:s + batch_size]
            Xb = X_train[bi].reshape(len(bi), -1).astype(np.float32)
            Pb = P_train[bi].copy()
            if augment:
                half = len(bi) // 2
                if half:
                    Xh, Ph = mirror_batch(
                        Xb[:half].reshape(half, N_PLANES, HEIGHT, WIDTH),
                        Pb[:half])
                    Xb[:half] = Xh.reshape(half, -1)
                    Pb[:half] = Ph
            if net_type == 'conv':
                Xb = Xb.reshape(len(bi), N_PLANES, HEIGHT, WIDTH)
            loss, ploss, vloss, grads = net.loss_and_grads(
                Xb, Pb, V_train[bi], value_weight)
            net.apply_adam(grads, lr=lr)
            losses.append(loss)
            plosses.append(ploss)
            vlosses.append(vloss)

        _, probs, pred_v, _ = net.forward(Xv)
        acc = float((probs.argmax(axis=1) == P_val).mean())
        accm = masked_accuracy(probs, P_val, M_val)
        top3m = masked_topk(probs, P_val, M_val, 3)
        mae = float(np.abs(pred_v - V_val).mean())

        curve['epoch'].append(ep)
        curve['train_loss'].append(float(np.mean(losses)))
        curve['policy_loss'].append(float(np.mean(plosses)))
        curve['value_loss'].append(float(np.mean(vlosses)))
        curve['val_policy_acc'].append(acc)
        curve['val_policy_acc_masked'].append(accm)
        curve['val_policy_top3_masked'].append(top3m)
        curve['val_value_mae'].append(mae)

        marker = ''
        if accm > best:
            best = accm
            marker = ' ★'
        print(f'  ep {ep:3d}  loss {np.mean(losses):.4f} '
              f'(p {np.mean(plosses):.4f}/v {np.mean(vlosses):.4f}) | '
              f'全格acc {acc:.3f} 合法acc {accm:.3f} 合法top3 {top3m:.3f} '
              f'| 价值MAE {mae:.3f}  [{time.time()-t_ep:.0f}s]{marker}',
              flush=True)

    os.makedirs(os.path.dirname(weights_path) or '.', exist_ok=True)
    net.save(weights_path)
    with open(curve_path, 'w', encoding='utf-8') as f:
        json.dump(curve, f, ensure_ascii=False, indent=1)
    print(f'权重已保存 {weights_path}; 曲线 {curve_path} '
          f'(最佳合法acc {best:.4f})')
    return net, curve


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/distill.npz')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--h1', type=int, default=HIDDEN1)
    ap.add_argument('--h2', type=int, default=HIDDEN2)
    ap.add_argument('--net', dest='net_type', default='fc',
                    choices=['fc', 'conv'])
    ap.add_argument('--value-weight', type=float, default=1.0)
    ap.add_argument('--weights', default='model/weights.npz')
    ap.add_argument('--curve', default='model/curve.json')
    ap.add_argument('--no-augment', action='store_true')
    args = ap.parse_args()
    train(args.data, weights_path=args.weights, curve_path=args.curve,
          epochs=args.epochs, batch_size=args.batch_size,
          lr=args.lr, h1=args.h1, h2=args.h2, net_type=args.net_type,
          value_weight=args.value_weight, augment=not args.no_augment)
