# -*- coding: utf-8 -*-
"""
PyTorch 策略-价值网络 (全连接版)
接口与 numpy 版统一，但使用 GPU 加速
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class TorchPolicyValueNet(nn.Module):
    """全连接策略-价值网络 (PyTorch)"""

    def __init__(self, h1=256, h2=128, seed=0):
        # 宽度与 numpy 版 PolicyValueNet 的默认值保持一致(单一事实来源见
        # network.HIDDEN1/HIDDEN2)。以前这里是 384/192, 于是 gpu_player
        # 转换 numpy 权重时形状不符, 直接崩。
        super().__init__()
        torch.manual_seed(seed)
        self.input_size = 1350  # 15*10*9

        self.fc1 = nn.Linear(self.input_size, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.policy_head = nn.Linear(h2, 90)   # 9*10 合法走法位置
        self.value_head = nn.Linear(h2, 1)

    def forward(self, x):
        """x: (B,1350) 或 (B,15,10,9) 或单个样本 -> (logits (B,90), value (B,))

        返回的是 **logits(未过 softmax)**: 训练用 CrossEntropyLoss 必须喂 logits,
        以前这里先 softmax 再送进 CrossEntropyLoss, 等于做了两次 softmax ——
        梯度方向几乎全错(实测梯度模长只有正确值的 2.8%), loss 恒被钉在 ln(90)。
        要概率请用 predict()。
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() > 2:
            # (B,15,10,9) -> (B,1350): 原来只在 dim==1 时处理, 于是
            # torch_train.py 传 (B,15,10,9) 时第一个 batch 就形状报错
            x = x.reshape(x.size(0), -1)
        x = x.to(next(self.parameters()).device)

        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        return self.policy_head(h), torch.tanh(self.value_head(h)).squeeze(1)

    def predict(self, x):
        """与 numpy 版 PolicyValueNet.predict 完全一致的接口:
        输入单个样本, 返回 (probs(90,) numpy, float)。

        以前直接返回 policy.cpu().numpy(), 形状是 (1,90) 而不是 (90,) ——
        调用方按 (90,) 用, 于是 len(probs)==1, 除索引 0 外概率全被当成 0,
        自我对弈实际总是走"第一个合法着法"。
        """
        self.eval()
        with torch.no_grad():
            logits, value = self.forward(x)
            probs = torch.softmax(logits, dim=1)
        return probs[0].cpu().numpy(), float(value.reshape(-1)[0])

    def loss_and_grads(self, x, p_target, v_target, policy_weight=1.0, value_weight=1.0):
        """计算损失并返回梯度 (供外部 apply_adam 兼容)"""
        self.train()
        policy, value = self.forward(x)
        p_target_t = torch.from_numpy(p_target).long().to(policy.device)
        v_target_t = torch.from_numpy(v_target).float().to(value.device)

        policy_loss = nn.CrossEntropyLoss()(policy, p_target_t)
        value_loss = nn.MSELoss()(value, v_target_t)
        loss = policy_weight * policy_loss + value_weight * value_loss

        loss.backward()

        grads = {}
        for name, param in self.named_parameters():
            if param.grad is not None:
                grads[name] = param.grad.data.clone()
        self.zero_grad()

        return (loss.item(), policy_loss.item(), value_loss.item(), grads)

    def apply_adam(self, grads, lr=0.001):
        """应用梯度 (兼容 numpy 版接口)"""
        for name, param in self.named_parameters():
            if name in grads:
                param.grad = grads[name].to(param.device)
        # 用 Adam 优化器
        if not hasattr(self, '_optimizer'):
            self._optimizer = optim.Adam(self.parameters(), lr=lr)
        else:
            for pg in self._optimizer.param_groups:
                pg['lr'] = lr
        self._optimizer.step()
        self.zero_grad()

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.load_state_dict(state)

    def to_device(self, device=None):
        """移到 GPU 或 CPU"""
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        return self.to(device)
