# -*- coding: utf-8 -*-
"""
棋谱学习器 (纯 CPU numpy 版): 用大师棋谱监督训练策略网络。

用法:
    python kifu_train.py                        # 默认 256/128, 输出 model/weights.npz
    python kifu_train.py --h1 64 --h2 32 --weights model/weights_small.npz

相对早期版本的四处修正(见 改进建议.md 第九节):
  1. 验证集**按对局**切分。之前按样本随机切分, 同一局的相邻手会同时出现在
     训练集和验证集里, val_acc 因此虚高、不可信。
  2. 命中率**只统计合法着法**。之前把 90 个输出格全算进分母, 其中大量是引擎
     永远不会选的非法格 —— 真实命中率被报低了 2 倍以上(22.8% vs 55.0%)。
  3. **镜像增广** c -> 8-c。这是棋规与编码的精确对称(已实测), 白捡一倍数据。
  4. 数据集用 **uint8** 存(各平面本来是 0/1), 5.2 万样本从 283 MB 降到 71 MB,
     避免 materialize 时出现两倍峰值。
"""

import os
import sys
import time
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kifu_parser import build_dataset_from_folder
from encode import mirror_batch
from network import PolicyValueNet, HIDDEN1, HIDDEN2
from conv_network import ConvPolicyValueNet
from metrics import masked_accuracy, masked_topk, split_by_game


def train_on_dataset(X, P, M, G, epochs=30, batch_size=128, lr=0.001,
                     model_dir='model', net_type='fc', val_ratio=0.1,
                     h1=HIDDEN1, h2=HIDDEN2, augment=True, seed=42,
                     weights_path=None, curve_path=None, value_weight=0.0,
                     fresh=False, allow_cold_resume=False):
    os.makedirs(model_dir, exist_ok=True)
    n = len(X)
    if n == 0:
        print("[棋谱训练] 没有样本！")
        return None

    rng = np.random.default_rng(seed)
    train_idx, val_idx = split_by_game(G, val_ratio, seed)
    X_train, P_train, M_train = X[train_idx], P[train_idx], M[train_idx]
    X_val, P_val, M_val = X[val_idx], P[val_idx], M[val_idx]
    V_train = np.zeros(len(train_idx), dtype=np.float32)
    V_val = np.zeros(len(val_idx), dtype=np.float32)

    if net_type == 'conv':
        net = ConvPolicyValueNet(seed=seed)
        weights_path = weights_path or os.path.join(model_dir, 'weights_conv.npz')
        curve_path = curve_path or os.path.join(model_dir,
                                                'kifu_conv_curve.json')
    else:
        net = PolicyValueNet(h1=h1, h2=h2, seed=seed)
        weights_path = weights_path or os.path.join(model_dir, 'weights.npz')
        curve_path = curve_path or os.path.join(model_dir, 'kifu_curve.json')

    resumed = False
    if fresh:
        print("[棋谱] --fresh: 忽略已有权重, 从随机初始化开始训练", flush=True)
    elif os.path.exists(weights_path):
        # 只有宽度一致才能接着训, 否则 params 与 h1/h2 会不一致
        try:
            probe = np.load(weights_path)
            compatible = (int(probe['W1'].shape[1]) == h1
                          and int(probe['W2'].shape[1]) == h2)
        except Exception:
            compatible = False
        if compatible:
            try:
                net.load(weights_path)
                resumed = True
                print(f"[棋谱] 从 {weights_path} 继续训练"
                      f"（优化器状态: "
                      f"{'已恢复' if net.adam_restored else '缺失'})",
                      flush=True)
            except Exception as e:
                print(f"[棋谱] 旧权重加载失败({e}), 从随机初始化开始", flush=True)
        else:
            print(f"[棋谱] {weights_path} 的宽度与 h1={h1}/h2={h2} 不符, "
                  f"从随机初始化开始", flush=True)

    # 从已收敛的权重接着训, 但优化器状态丢了 -> 默认直接拒绝, 不要"压低学习率凑合"。
    # 实测证据(同一套按对局切分的验证集):
    #     lr=1e-3 跑 1   轮 : 合法命中 0.683 -> 0.140   (一步打崩)
    #     lr=1e-4 跑 1   轮 : 0.399
    #     lr=1e-5 跑 1   轮 : 0.677                     (看着没事)
    #     lr=1e-5 跑 100 轮 : 0.645 -> 0.244            (慢慢走远, 一样毁掉)
    # 最后一行是关键: 把学习率压小只是"拖慢", 不是"保护" —— 跑得够久照样废掉。
    # 所以默认中止, 要续训必须显式加 --allow-cold-resume 自己承担。
    if resumed and not net.adam_restored:
        if not allow_cold_resume:
            print("[棋谱] 已中止: 有旧权重, 但缺少优化器状态边车(.adam.npz)。",
                  flush=True)
            print("       冷优化器接着训会毁掉已收敛的模型 —— 实测:", flush=True)
            print("         lr=1e-3 跑   1 轮: 合法命中 0.683 -> 0.140", flush=True)
            print("         lr=1e-5 跑 100 轮: 0.645 -> 0.244", flush=True)
            print("       请二选一:", flush=True)
            print("         重新训练(推荐): 加 --fresh", flush=True)
            print("         坚持续训      : 加 --allow-cold-resume", flush=True)
            return None
        print("[棋谱] --allow-cold-resume: 明知有风险仍要续训, "
              f"学习率压到 {lr/100:.2e}", flush=True)

    # --fresh 是"从零开始一次真正的训练": 权重从随机初始化起, 曲线也必须从头
    # 编号。否则新训练的 epoch 会接在旧曲线后面(比如从 331 开始), 图表和
    # "最佳" 判断全都会误导。旧曲线归档而不是删除。
    if fresh and curve_path and os.path.exists(curve_path):
        prev = curve_path + '.prev.json'
        try:
            os.replace(curve_path, prev)
            print(f"[棋谱] --fresh: 旧曲线已归档为 {prev}", flush=True)
        except Exception as e:
            print(f"[棋谱] --fresh: 旧曲线归档失败({e}), 继续", flush=True)

    curve = {'epoch': [], 'train_loss': [], 'val_acc': [],
             'val_top3': [], 'val_acc_masked': [], 'val_top3_masked': []}
    if curve_path and os.path.exists(curve_path):
        try:
            with open(curve_path, encoding='utf-8') as f:
                old = json.load(f)
            if isinstance(old, dict) and 'epoch' in old:
                curve = old
                # 老曲线只有 epoch/train_loss/val_acc 三个键。新指标必须用
                # None 补齐到同样长度, 否则画图时 430 个 epoch 对上 100 个点,
                # 会整体错位。
                n_old = len(curve.get('epoch') or [])
                for k in ('val_top3', 'val_acc_masked', 'val_top3_masked'):
                    arr = curve.setdefault(k, [])
                    while len(arr) < n_old:
                        arr.append(None)
        except Exception:
            pass
    start_epoch = curve['epoch'][-1] if curve.get('epoch') else 0

    def _safe_max(seq):
        vals = [x for x in (seq or []) if isinstance(x, (int, float))]
        return max(vals) if vals else 0.0

    best = _safe_max(curve.get('val_acc_masked')) or \
        _safe_max(curve.get('val_acc'))

    n_games = len(np.unique(G))
    # 验证集一次性转 float32, 不要每个 epoch 重新分配 28 MB
    Xv = X_val.reshape(len(val_idx), -1).astype(np.float32)
    if net_type == 'conv':
        Xv = Xv.reshape(len(val_idx), 15, 10, 9)
    print(f"[棋谱] 总 {n} 个局面 / {n_games} 局 | 训练 {len(train_idx)} "
          f"验证 {len(val_idx)} | 网络 {net_type} h1={h1} h2={h2} "
          f"| 镜像增广 {'开' if augment else '关'}", flush=True)

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        perm = rng.permutation(len(train_idx))
        losses = []
        for s in range(0, len(perm), batch_size):
            bi = perm[s:s + batch_size]
            Xb = X_train[bi].reshape(len(bi), -1).astype(np.float32)
            Pb = P_train[bi].copy()
            if augment:
                # 一半样本做镜像, 等效数据翻倍
                half = len(bi) // 2
                if half:
                    Xh, Ph = mirror_batch(
                        Xb[:half].reshape(half, 15, 10, 9), Pb[:half])
                    Xb[:half] = Xh.reshape(half, -1)
                    Pb[:half] = Ph
            if net_type == 'conv':
                Xb = Xb.reshape(len(bi), 15, 10, 9)
            loss, ploss, vloss, grads = net.loss_and_grads(
                Xb, Pb, V_train[bi], value_weight)
            net.apply_adam(grads, lr=lr)
            losses.append(ploss)

        # 校验(不做增广)
        _, probs, _, _ = net.forward(Xv)
        acc = float((probs.argmax(axis=1) == P_val).mean())
        top3 = float((np.argsort(-probs, axis=1)[:, :3] ==
                      P_val[:, None]).any(axis=1).mean())
        accm = masked_accuracy(probs, P_val, M_val)
        top3m = masked_topk(probs, P_val, M_val, 3)
        epoch_num = start_epoch + ep

        curve['epoch'].append(epoch_num)
        curve['train_loss'].append(float(np.mean(losses)))
        curve['val_acc'].append(acc)
        curve['val_top3'].append(top3)
        curve['val_acc_masked'].append(accm)
        curve['val_top3_masked'].append(top3m)

        marker = ''
        if accm > best:
            best = accm
            marker = ' ★'
            net.save(weights_path)

        print(f"  ep {epoch_num:4d}  loss {np.mean(losses):.4f}  "
              f"全格acc {acc:.3f} | 合法acc {accm:.3f} 合法top3 {top3m:.3f}"
              f"  [{time.time()-t_ep:.0f}s]{marker}", flush=True)

    with open(curve_path, 'w', encoding='utf-8') as f:
        json.dump(curve, f, ensure_ascii=False, indent=1)
    print(f"[棋谱] 完成! 最佳合法acc {best:.4f} | {weights_path} | {curve_path}")
    return weights_path

def main():
    ap = argparse.ArgumentParser(description='棋谱学习 (CPU, 已修正切分与指标)')
    ap.add_argument('--kifu-dir', default='kifu')
    ap.add_argument('--net', choices=['fc', 'conv'], default='fc')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--max-games', type=int, default=0)
    ap.add_argument('--h1', type=int, default=HIDDEN1)
    ap.add_argument('--h2', type=int, default=HIDDEN2)
    ap.add_argument('--weights', default=None,
                    help='输出权重路径(默认 model/weights.npz, 小心覆盖)')
    ap.add_argument('--curve', default=None)
    ap.add_argument('--no-augment', action='store_true')
    ap.add_argument('--data', default=None,
                    help='数据集缓存 .npz: 存在就直接读, 不存在则解析棋谱并写出'
                         '(避免每次实验都重新解析 1072 个文件)')
    ap.add_argument('--fresh', action='store_true',
                    help='忽略已有权重, 从随机初始化开始训练。'
                         '不带这个参数时会"接着训", 而如果缺少优化器状态边车'
                         '(.adam.npz), 默认直接中止(冷优化器续训会毁模型)')
    ap.add_argument('--allow-cold-resume', action='store_true',
                    help='明知有风险仍要用冷优化器续训(实测跑够久一样会毁模型)')
    args = ap.parse_args()

    print("=" * 60)
    print("  棋谱学习 (纯 CPU)")
    print("=" * 60)

    t0 = time.time()
    if args.data and os.path.exists(args.data):
        d = np.load(args.data)
        X, P, M, G = d['X'], d['P'], d['M'], d['G']
        print(f"[棋谱] 读取缓存数据集 {args.data}: {len(X)} 个局面", flush=True)
    else:
        X, P, M, G = build_dataset_from_folder(
            args.kifu_dir,
            max_games=args.max_games if args.max_games else None,
            quiet=True)
        print(f"[棋谱] 数据构建用时 {time.time()-t0:.0f}s", flush=True)
        if args.data and len(X) > 0:
            os.makedirs(os.path.dirname(args.data) or '.', exist_ok=True)
            np.savez_compressed(args.data, X=X, P=P, M=M, G=G)
            print(f"[棋谱] 数据集已缓存到 {args.data}", flush=True)
    if len(X) == 0:
        print("没有棋谱！把 .txt 棋谱放到 kifu/ 目录")
        return

    done = train_on_dataset(X, P, M, G, epochs=args.epochs,
                            batch_size=args.batch_size, lr=args.lr,
                            net_type=args.net, h1=args.h1, h2=args.h2,
                            augment=not args.no_augment,
                            weights_path=args.weights, curve_path=args.curve,
                            fresh=args.fresh,
                            allow_cold_resume=args.allow_cold_resume)
    if done is None:
        print("\n[棋谱] 训练没有执行(原因见上)。", flush=True)
        sys.exit(1)
    print(f"\n总用时 {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
