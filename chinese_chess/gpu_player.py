# -*- coding: utf-8 -*-
"""
GPU 版对弈玩家 (PyTorch + CUDA)

设计:
  - 搜索框架完全继承最新加强的 ChessAI (深 Alpha-Beta、置换表、
    空着裁剪、静态搜索、检查延伸、PVS)；
  - GPU 只负责"策略网络推理"，给安静走法排序加分；
  - 叶节点仍用手工评估 (棋谱训练只训了策略, 价值头不可信)；
  - 支持把 CPU 的 numpy 权重 (model/weights.npz) 自动转换成
    PyTorch GPU 权重, 无需重新训练。
"""

import numpy as np
import torch

from ai import ChessAI
from evaluate import PIECE_VALUE
from encode import board_to_tensor, flatten_tensor
from torch_network import TorchPolicyValueNet
from torch_conv_network import TorchConvPolicyValueNet


def pick_device(device=None):
    if device is not None:
        return device
    return 'cuda' if torch.cuda.is_available() else 'cpu'


# 界面每一步都会重新构造一次 AI 对象, 所以"部署成功"这类信息只能报一次 ——
# 否则控制台会每步刷好几行, 把真正的报错埋掉。
_ANNOUNCED = set()


def _announce_once(key, msg):
    if key in _ANNOUNCED:
        return
    _ANNOUNCED.add(key)
    print(msg)


def numpy_weights_to_torch(npz_path, net, device):
    """把 numpy FC 权重复制进同结构的 PyTorch 网络。

    numpy FC 层布局与 torch Linear 一致, 直接按形状映射。
    """
    data = np.load(npz_path)
    state = net.state_dict()

    # numpy 权重命名 -> torch 命名 (按形状顺序对应)
    # PolicyValueNet: W1,b1 W2,b2 Wp,bp Wv,bv
    mapping = [
        ('W1', 'fc1.weight'), ('b1', 'fc1.bias'),
        ('W2', 'fc2.weight'), ('b2', 'fc2.bias'),
        ('Wp', 'policy_head.weight'), ('bp', 'policy_head.bias'),
        ('Wv', 'value_head.weight'), ('bv', 'value_head.bias'),
    ]
    converted = {}
    for nk, tk in mapping:
        if nk in data.files and tk in state:
            arr = np.asarray(data[nk])
            t = torch.from_numpy(arr).float()
            tgt_shape = tuple(state[tk].shape)
            if tuple(t.shape) == tgt_shape:
                pass
            elif t.dim() == 2 and tuple(t.T.shape) == tgt_shape:
                # numpy FC 权重为 (in, out), torch Linear 为 (out, in)
                t = t.T.contiguous()
            else:
                # 以前这里静默 reshape, 形状不符时会在别处炸出难懂的报错。
                # 形状不符说明网络宽度与权重文件不一致, 必须直接报出来。
                raise ValueError(
                    f'{nk} 形状 {tuple(t.shape)} 与 torch 的 {tgt_shape} 不符; '
                    f'网络宽度要和 .npz 里的一致(见 load_gpu_net)')
            converted[tk] = t.to(device)
    net.load_state_dict(converted, strict=False)
    return net


def load_gpu_net(weights_path, net_type='auto', device=None):
    """加载 GPU 网络。weights_path 可为 torch .pth 或 numpy .npz。"""
    device = pick_device(device)
    is_numpy = weights_path.endswith('.npz')

    if net_type == 'auto':
        if is_numpy:
            d = np.load(weights_path)
            net_type = 'conv' if 'Wc' in d.files else 'fc'
        else:
            net_type = 'fc'

    if net_type == 'conv':
        net = TorchConvPolicyValueNet().to(device)
    else:
        # 宽度直接从 .npz 里读, 不要写死: train_local.py / self_play_train.py /
        # train.py 历史上分别用过 256/128 和 384/192, 写死就会形状不符崩掉。
        if is_numpy:
            d = np.load(weights_path)
            h1, h2 = int(d['W1'].shape[1]), int(d['W2'].shape[1])
        else:
            h1, h2 = 256, 128
        net = TorchPolicyValueNet(h1=h1, h2=h2).to(device)
        _announce_once(('w', h1, h2, str(device)),
                       f"[GPU] torch 网络宽度按权重文件取 h1={h1} h2={h2}")

    if is_numpy:
        if net_type == 'fc':
            numpy_weights_to_torch(weights_path, net, device)
        else:
            # 卷积 numpy 权重结构差异较大, 建议用 GPU 训练脚本直接生成
            raise ValueError(
                '卷积 numpy 权重暂不支持自动转换，请用 GPU 训练生成 .pth')
    else:
        state = torch.load(weights_path, map_location=device, weights_only=True)
        net.load_state_dict(state)

    net.eval()
    return net, device, net_type


class GpuHybridAI(ChessAI):
    """GPU 策略网络 + 强 ChessAI 搜索。"""

    def __init__(self, weights_path='model/weights.npz', level='hard',
                 max_depth=8, time_ms=20000, net_type='auto',
                 device=None, policy_weight=400.0, net_ply_limit=3):
        super().__init__(level)
        self.max_depth = max_depth
        self.time_ms = time_ms
        self.policy_weight = policy_weight
        # 只在搜索树前 net_ply_limit 层调用 GPU 网络, 更深层用纯CPU排序
        self.net_ply_limit = net_ply_limit
        self.net, self.device, self.net_type = load_gpu_net(
            weights_path, net_type, device)
        _announce_once(('d', net_type, str(self.device), max_depth, time_ms),
                       f"[GPU] 网络 {net_type} 已部署到 {self.device} | "
                       f"depth={max_depth} time={time_ms}ms "
                       f"net_ply<={net_ply_limit}")

    @torch.inference_mode()
    def _get_policy(self, board):
        x = flatten_tensor(board_to_tensor(board))
        t = torch.from_numpy(np.asarray(x)).float().unsqueeze(0).to(self.device)
        logits, _ = self.net(t)
        # 网络 forward 现在返回 logits(为了 CrossEntropyLoss 正确), 这里要概率
        policy = torch.softmax(logits, dim=1)
        return policy.squeeze(0).cpu().numpy()

    def order_moves(self, board, moves, tt_move, ply=0):
        # 深层节点: 不用网络, 直接走父类纯CPU快速排序, 省去GPU往返。
        # 残局(盘面已简化)也不用网络: 它的意见在残局里是噪声, 反而会误导
        # LMR 裁掉真正的赢法 (实测车兵 vs 士象全, 用网络 100 手收不了尾,
        # 关掉网络 24 手取胜)。
        if ply > self.net_ply_limit or not getattr(self, '_net_ok', True):
            return super().order_moves(board, moves, tt_move, ply)
        try:
            policy = self._get_policy(board)
        except Exception:
            policy = None
        killer_slots = self.killers.get(ply, [])

        def key(m):
            s = 0
            if self._same_move(m, tt_move):
                s += 10_000_000
            if m.captured != '.':
                victim = PIECE_VALUE[m.captured.upper()]
                attacker = PIECE_VALUE[board.grid[m.fr][m.fc].upper()]
                s += 1_000_000 + victim * 10 - attacker
            else:
                if self._same_move(
                        m, killer_slots[0] if len(killer_slots) > 0 else None):
                    s += 900_000
                elif self._same_move(
                        m, killer_slots[1] if len(killer_slots) > 1 else None):
                    s += 800_000
                s += self.history.get((m.fr, m.fc, m.tr, m.tc), 0)
                if policy is not None:
                    s += self.policy_weight * float(policy[m.tr * 9 + m.tc])
            return s

        moves.sort(key=key, reverse=True)
        return moves
