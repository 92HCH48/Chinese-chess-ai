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

    def __init__(self, h1=384, h2=192, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.input_size = 1350  # 15*10*9

        self.fc1 = nn.Linear(self.input_size, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.policy_head = nn.Linear(h2, 90)   # 9*10 合法走法位置
        self.value_head = nn.Linear(h2, 1)

    def forward(self, x):
        """x: (B, 1350) -> policy_probs (B, 90), value (B,)"""
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = x.to(next(self.parameters()).device)

        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        policy = torch.softmax(self.policy_head(h), dim=1)
        value = torch.tanh(self.value_head(h)).squeeze(1)
        return policy, value

    def predict(self, x):
        """接口兼容: 返回 numpy (policy_probs, value)"""
        self.eval()
        with torch.no_grad():
            policy, value = self.forward(x)
        return policy.cpu().numpy(), value.cpu().numpy()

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
