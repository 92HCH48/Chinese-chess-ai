# -*- coding: utf-8 -*-
"""
PyTorch 网络棋手 (GPU 加速推理)
"""

import os
import torch
import numpy as np
from board import Board, Move, RED, BLACK
from encode import board_to_tensor, move_target_index


class TorchNetPlayer:
    """PyTorch 网络棋手"""

    def __init__(self, weight_path, net_type='fc', device=None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device

        if net_type == 'conv':
            from torch_conv_network import TorchConvPolicyValueNet
            self.net = TorchConvPolicyValueNet().to_device(device)
        else:
            from torch_network import TorchPolicyValueNet
            self.net = TorchPolicyValueNet().to_device(device)

        self.net.load(weight_path)
        self.net.eval()
        print(f"[TorchNetPlayer] 加载权重 {weight_path} -> {device}")

    def choose_move(self, board):
        legal = board.gen_legal_moves()
        if not legal:
            return None

        tensor = board_to_tensor(board)  # (15,10,9)

        # 批量推理支持
        self.net.eval()
        with torch.no_grad():
            policy, value = self.net.predict(tensor)

        # 在合法走法中选概率最高的
        best_move = None
        best_prob = -1
        for m in legal:
            idx = move_target_index(m)
            p = float(policy[idx]) if idx < len(policy) else 0
            if p > best_prob:
                best_prob = p
                best_move = m

        return best_move

    def get_policy(self, board):
        """返回完整策略分布 (用于调试)"""
        tensor = board_to_tensor(board)
        self.net.eval()
        with torch.no_grad():
            policy, value = self.net.predict(tensor)
        return policy, float(value)
