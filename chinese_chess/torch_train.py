# -*- coding: utf-8 -*-
"""
PyTorch GPU 训练器 - 支持知识蒸馏 + 自对弈 + 无限循环
用法:
  python torch_train.py --mode distill        # 知识蒸馏
  python torch_train.py --mode selfplay       # 自对弈
  python torch_train.py --mode infinite       # 无限循环 (蒸馏+自对弈交替)
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from board import Board, Move, RED, BLACK
from ai import ChessAI
from encode import board_to_tensor, move_target_index


def get_net(net_type, device):
    if net_type == 'conv':
        from torch_conv_network import TorchConvPolicyValueNet
        net = TorchConvPolicyValueNet()
    else:
        from torch_network import TorchPolicyValueNet
        net = TorchPolicyValueNet()
    return net.to_device(device)


# ============================================================
# 知识蒸馏
# ============================================================

def generate_distill_data(n_games, teacher_time_ms=200, plies=80,
                          data_dir='data', start_seed=100,
                          opening_random=8, mid_random=0.10):
    os.makedirs(data_dir, exist_ok=True)
    existing_file = os.path.join(data_dir, 'all_distill.npz')

    existing_X, existing_P, existing_V = [], [], []
    if os.path.exists(existing_file):
        old = np.load(existing_file)
        existing_X = list(old['X'])
        existing_P = list(old['policy'])
        existing_V = list(old['value'])
        print(f"[数据] 已有 {len(existing_X)} 条历史数据")

    all_X, all_P, all_V = list(existing_X), list(existing_P), list(existing_V)
    new_count = 0

    for g in range(n_games):
        board = Board()
        ai = ChessAI('normal')
        ai.time_ms = teacher_time_ms
        rng = np.random.default_rng(start_seed + g)

        for ply in range(plies):
            legal = board.gen_legal_moves()
            if not legal:
                break
            tensor = board_to_tensor(board)
            teacher_move = ai.choose_move(board)
            teacher_score = getattr(ai, 'last_score', 0)
            target_idx = move_target_index(teacher_move) if teacher_move else 0
            value_label = np.tanh(teacher_score / 600.0)
            # ai.last_score 已是**当前走子方**视角, 与 generate_data.py 和
            # player.VALUE_SCALE 一致; 再翻一次会变成红方视角, 而消费方
            # (torch_hybrid_player._eval) 是按走子方视角融合的 —— 于是黑方
            # 走子的每一层符号都反了。

            all_X.append(tensor)
            all_P.append(target_idx)
            all_V.append(value_label)
            new_count += 1

            if ply < opening_random:
                move = legal[rng.integers(len(legal))]
            elif rng.random() < mid_random:
                move = legal[rng.integers(len(legal))]
            else:
                move = teacher_move
            board.make_move(move)

        if (g + 1) % 5 == 0 or g == n_games - 1:
            print(f"[数据] {g+1}/{n_games} 局, +{new_count}", flush=True)

    X = np.array(all_X, dtype=np.float32)
    P = np.array(all_P, dtype=np.int64)
    V = np.array(all_V, dtype=np.float32)
    idx = np.random.permutation(len(X))
    X, P, V = X[idx], P[idx], V[idx]
    np.savez_compressed(existing_file, X=X, policy=P, value=V)
    print(f"[数据] 总计 {len(X)} 条 -> {existing_file}")
    return existing_file


def prune_data(data_path, max_samples=50000):
    if not os.path.exists(data_path):
        return
    data = np.load(data_path)
    X, P, V = data['X'], data['policy'], data['value']
    if len(X) > max_samples:
        keep = len(X) - max_samples
        np.savez_compressed(data_path, X=X[keep:], policy=P[keep:], value=V[keep:])
        print(f"[清理] 保留最新 {max_samples} 条 (删 {len(data['X'])-max_samples})")


# ============================================================
# 自对弈
# ============================================================

def play_self_games(net, n_games, plies=80, exploration=0.15, start_seed=1000):
    X_list, P_list, V_list = [], [], []

    for g in range(n_games):
        board = Board()
        rng = np.random.default_rng(start_seed + g)
        prob_cache = {}
        device = next(net.parameters()).device

        def get_probs(b):
            key = b.to_fen()
            if key not in prob_cache:
                tensor = board_to_tensor(b)
                net.eval()
                with torch.no_grad():
                    probs, value = net.predict(tensor)
                prob_cache[key] = (probs, float(value))
            return prob_cache[key]

        moves_record = []
        game_over = False

        for ply in range(plies):
            legal = board.gen_legal_moves()
            if not legal:
                game_over = True
                break

            probs, value = get_probs(board)
            tensor = board_to_tensor(board).copy()

            if rng.random() < exploration:
                chosen = legal[rng.integers(len(legal))]
            else:
                best_move, best_prob = None, -1
                for m in legal:
                    idx = m.tr * 9 + m.tc
                    p = float(probs[idx]) if idx < len(probs) else 0
                    if p > best_prob:
                        best_prob, best_move = p, m
                chosen = best_move if best_move else legal[0]

            target_idx = move_target_index(chosen)
            moves_record.append((tensor, target_idx))
            board.make_move(chosen)

        for i, (tensor, target_idx) in enumerate(moves_record):
            side_at_step = RED if i % 2 == 0 else BLACK
            if game_over:
                loser = board.side
                winner = BLACK if loser == RED else RED
                step_value = 1.0 if side_at_step == winner else -1.0
            else:
                step_value = 0.0
            X_list.append(tensor)
            P_list.append(target_idx)
            V_list.append(step_value)

    return np.array(X_list), np.array(P_list, dtype=np.int64), np.array(V_list, dtype=np.float32)


# ============================================================
# 训练循环
# ============================================================

def train_on_data(net, X, P, V, epochs=30, batch_size=256, lr=0.001,
                  model_dir='model', curve_name='torch_curve.json',
                  weight_name='torch_weights.pt', val_split=0.15,
                  device=None):
    os.makedirs(model_dir, exist_ok=True)
    n = len(X)
    rng = np.random.default_rng(42)
    idx = rng.permutation(n)
    n_val = max(1, int(n * val_split))
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    X_train = X[train_idx]
    X_val = X[val_idx]
    P_train, P_val = P[train_idx], P[val_idx]
    V_train, V_val = V[train_idx], V[val_idx]

    # 转到 GPU tensor
    X_train_t = torch.from_numpy(X_train).float()
    X_val_t = torch.from_numpy(X_val).float()
    P_train_t = torch.from_numpy(P_train).long()
    P_val_t = torch.from_numpy(P_val).long()
    V_train_t = torch.from_numpy(V_train).float()
    V_val_t = torch.from_numpy(V_val).float()

    weight_path = os.path.join(model_dir, weight_name)
    curve_path = os.path.join(model_dir, curve_name)

    # 加载旧权重
    if os.path.exists(weight_path):
        try:
            net.load(weight_path)
            net.to_device(device)
            print(f"[训练] 加载旧权重继续")
        except:
            pass

    curve = {'epoch': [], 'train_loss': [], 'val_policy_acc': [], 'val_value_mae': []}
    if os.path.exists(curve_path):
        with open(curve_path) as f:
            curve = json.load(f)

    start_epoch = curve['epoch'][-1] if curve['epoch'] else 0
    best_acc = max(curve.get('val_policy_acc', [0]) + [0])

    criterion_p = torch.nn.CrossEntropyLoss()
    criterion_v = torch.nn.MSELoss()
    # Adam 状态必须跨调用保留: 以前每轮(自我对弈 round / 无限训练 cycle)都新建
    # 一个 Adam, 动量/二阶矩全部归零, 每轮第一步的更新完全被第一份梯度主导。
    optimizer = getattr(net, '_train_optimizer', None)
    if optimizer is None:
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        net._train_optimizer = optimizer
    else:
        for pg in optimizer.param_groups:
            pg['lr'] = lr

    n_train = len(train_idx)

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        n_batches = 0

        for s in range(0, n_train, batch_size):
            bi = perm[s:s + batch_size]
            xb = X_train_t[bi].to(device)
            pb = P_train_t[bi].to(device)
            vb = V_train_t[bi].to(device)

            policy, value = net(xb)
            loss = criterion_p(policy, pb) + criterion_v(value, vb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        # 验证
        net.eval()
        with torch.no_grad():
            policy_v, value_v = net(X_val_t)
        val_acc = (policy_v.argmax(dim=1) == P_val_t).float().mean().item()
        val_mae = (value_v - V_val_t).abs().mean().item()

        avg_loss = epoch_loss / max(n_batches, 1)
        epoch_num = start_epoch + ep

        curve['epoch'].append(epoch_num)
        curve['train_loss'].append(avg_loss)
        curve['val_policy_acc'].append(val_acc)
        curve['val_value_mae'].append(val_mae)

        marker = ""
        if val_acc > best_acc:
            best_acc = val_acc
            marker = " ★"
            net.save(weight_path)

        print(f"  ep {epoch_num:4d}  loss {avg_loss:.4f}  "
              f"val_acc {val_acc:.3f}{marker}  val_mae {val_mae:.3f}", flush=True)

    with open(curve_path, 'w') as f:
        json.dump(curve, f, indent=2)

    print(f"[训练] 最佳 val_acc: {best_acc:.3f} | 权重: {weight_path}")
    return weight_path


# ============================================================
# 评估
# ============================================================

def evaluate(net, n_games=10, time_ms=100, depth=4):
    from torch_hybrid_player import TorchHybridPlayer
    device = next(net.parameters()).device
    hybrid = TorchHybridPlayer.__new__(TorchHybridPlayer)
    hybrid.net = net
    hybrid.device = device
    hybrid.time_ms = time_ms
    hybrid.max_depth = depth
    hybrid.start_time = 0
    hybrid.nodes = 0
    hybrid.stop = False

    wins = draws = losses = 0
    for g in range(n_games):
        board = Board()
        ai = ChessAI('normal')
        ai.time_ms = time_ms

        for ply in range(200):
            # 三次重复判和: 以前靠 200 手循环兜底, 会把死循环记成"和棋"
            if board.is_draw():
                draws += 1
                break
            legal = board.gen_legal_moves()
            if not legal:
                if board.side == RED:
                    losses += 1
                else:
                    wins += 1
                break

            if board.side == RED:
                move = hybrid.choose_move(board)
            else:
                move = ai.choose_move(board)

            board.make_move(move)
        else:
            draws += 1

    total = wins + draws + losses
    wr = (wins + 0.5 * draws) / total * 100 if total else 0
    print(f"[评估] 混合AI vs 搜索: 胜{wins} 和{draws} 负{losses} | 胜率 {wr:.0f}%")
    return {'wins': wins, 'draws': draws, 'losses': losses, 'win_rate': wr}


# ============================================================
# 主循环
# ============================================================

def run_distill(args):
    print("=" * 50)
    print("  PyTorch GPU 训练 - 知识蒸馏")
    print("=" * 50)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  设备: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 50)

    net = get_net(args.net, device)
    t0 = time.time()

    print(f"\n[Step 1] 生成数据 ({args.games} 局)")
    data_path = generate_distill_data(args.games, args.teacher_time)
    prune_data(data_path, args.max_data)

    print(f"\n[Step 2] 训练 ({args.epochs} epochs)")
    data = np.load(data_path)
    weight_path = train_on_data(
        net, data['X'], data['policy'], data['value'],
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        device=device)

    if not args.skip_eval:
        print(f"\n[Step 3] 评估")
        evaluate(net, n_games=args.eval_games)

    print(f"\n总用时: {time.time()-t0:.0f}s")


def run_selfplay(args):
    print("=" * 50)
    print("  PyTorch GPU 训练 - 自对弈")
    print("=" * 50)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  设备: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 50)

    net = get_net(args.net, device)
    weight_path = os.path.join('model', 'torch_weights.pt')

    # 加载预训练
    pretrained = os.path.join('model', 'torch_weights.pt')
    if os.path.exists(pretrained):
        net.load(pretrained)
        net.to_device(device)
        print("[自对弈] 加载已有权重")

    # 也尝试加载 numpy 版权重
    np_pretrained = os.path.join('model', 'weights.npz')
    np_self = os.path.join('model', 'weights_self.npz')
    if not os.path.exists(pretrained):
        for np_path in [np_pretrained, np_self]:
            if os.path.exists(np_path):
                print(f"[自对弈] 找到 numpy 预训练 {np_path}，但 PyTorch 无法直接加载")
                print("[自对弈] 将从随机权重开始")
                break

    all_X, all_P, all_V = [], [], []
    total_games = 0

    for r in range(1, args.rounds + 1):
        t0 = time.time()
        print(f"\n--- Round {r}/{args.rounds}: 自对弈 {args.games} 局 ---")

        X_new, P_new, V_new = play_self_games(
            net, args.games, exploration=args.exploration,
            start_seed=r * 100)
        total_games += args.games

        all_X.append(X_new)
        all_P.append(P_new)
        all_V.append(V_new)

        X_all = np.concatenate(all_X)
        P_all = np.concatenate(all_P)
        V_all = np.concatenate(all_V)
        print(f"[数据] 累计 {len(X_all)} 条")

        # 只保留最近的样本（防止内存爆炸）
        max_keep = 30000
        if len(X_all) > max_keep:
            keep = len(X_all) - max_keep
            X_all = X_all[keep:]
            P_all = P_all[keep:]
            V_all = V_all[keep:]
            all_X = [X_all]
            all_P = [P_all]
            all_V = [V_all]

        print(f"[训练] {args.train_epochs} epochs on GPU...")
        train_on_data(
            net, X_all, P_all, V_all,
            epochs=args.train_epochs, batch_size=args.batch_size, lr=args.lr,
            device=device, weight_name='torch_weights.pt',
            curve_name='torch_selfplay_curve.json')

        elapsed = time.time() - t0
        print(f"  Round {r} 用时 {elapsed:.0f}s | 总对局 {total_games}")

    print(f"\n自对弈完成! 总对局 {total_games}")


def run_infinite(args):
    print("=" * 50)
    print("  PyTorch GPU - 无限训练")
    print("  按 Ctrl+C 停止")
    print("=" * 50)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  GPU: {torch.cuda.get_device_name(0) if device=='cuda' else 'CPU模式'}")

    cycle = 0
    while True:
        cycle += 1
        t0 = time.time()

        # 蒸馏
        print(f"\n{'='*50}")
        print(f"[Cycle {cycle}] 知识蒸馏")
        print(f"{'='*50}")
        data_path = generate_distill_data(args.games, args.teacher_time)
        prune_data(data_path, args.max_data)
        data = np.load(data_path)

        net = get_net(args.net, device)
        train_on_data(net, data['X'], data['policy'], data['value'],
                      epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                      device=device)

        # 自对弈
        print(f"\n{'='*50}")
        print(f"[Cycle {cycle}] 自对弈")
        print(f"{'='*50}")
        net2 = get_net(args.net, device)
        wp = os.path.join('model', 'torch_weights.pt')
        if os.path.exists(wp):
            net2.load(wp)
            net2.to_device(device)

        all_X, all_P, all_V = [], [], []
        for sr in range(args.sp_rounds):
            X_s, P_s, V_s = play_self_games(
                net2, args.sp_games, exploration=args.exploration,
                start_seed=(cycle * 100 + sr))
            all_X.append(X_s); all_P.append(P_s); all_V.append(V_s)

        X_all = np.concatenate(all_X)[-30000:]
        P_all = np.concatenate(all_P)[-30000:]
        V_all = np.concatenate(all_V)[-30000:]

        train_on_data(net2, X_all, P_all, V_all,
                      epochs=args.sp_epochs, batch_size=args.batch_size, lr=args.lr,
                      device=device, weight_name='torch_weights.pt',
                      curve_name='torch_selfplay_curve.json')

        elapsed = time.time() - t0
        print(f"\n[Cycle {cycle}] 完成! 用时 {elapsed:.0f}s")
        print(f"[{time.strftime('%H:%M:%S')}] 等待下一轮...\n")


def main():
    ap = argparse.ArgumentParser(description='PyTorch GPU 象棋训练')
    ap.add_argument('--mode', choices=['distill', 'selfplay', 'infinite'],
                    default='distill', help='训练模式')
    ap.add_argument('--net', choices=['fc', 'conv'], default='fc')
    ap.add_argument('--games', type=int, default=50)
    ap.add_argument('--teacher-time', type=int, default=200)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--max-data', type=int, default=50000)
    ap.add_argument('--skip-eval', action='store_true')
    ap.add_argument('--eval-games', type=int, default=10)
    # 自对弈参数
    ap.add_argument('--rounds', type=int, default=20)
    ap.add_argument('--train-epochs', type=int, default=15)
    ap.add_argument('--exploration', type=float, default=0.15)
    # 无限模式自对弈子参数
    ap.add_argument('--sp-rounds', type=int, default=3)
    ap.add_argument('--sp-games', type=int, default=10)
    ap.add_argument('--sp-epochs', type=int, default=10)
    args = ap.parse_args()

    if args.mode == 'distill':
        run_distill(args)
    elif args.mode == 'selfplay':
        run_selfplay(args)
    elif args.mode == 'infinite':
        run_infinite(args)


if __name__ == '__main__':
    main()
