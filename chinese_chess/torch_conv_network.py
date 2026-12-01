# -*- coding: utf-8 -*-
"""
PyTorch 卷积策略-价值网络 (im2col 风格，GPU 加速)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class TorchConvPolicyValueNet(nn.Module):
    """卷积策略-价值网络 (PyTorch)"""

    def __init__(self, filters=64, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.filters = filters

        # 输入: (B, 15, 10, 9)
        self.conv1 = nn.Conv2d(15, filters, 3, padding=1)
        self.conv2 = nn.Conv2d(filters, filters, 3, padding=1)
        self.conv3 = nn.Conv2d(filters, filters, 3, padding=1)

        self.policy_head = nn.Linear(filters * 10 * 9, 90)
        self.value_head = nn.Sequential(
            nn.Linear(filters * 10 * 9, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh()
        )

    def forward(self, x):
        """x: numpy (B,15,10,9) 或 torch tensor -> (logits (B,90), value (B,))

        返回 **logits**, 不是概率: CrossEntropyLoss 需要 logits。以前先 softmax
        再送进 CrossEntropyLoss, 等于做了两次 softmax(梯度只有正确值的 2.8%)。
        要概率请用 predict()。
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.dim() == 2:
            # 传进来的是展平样本 (B,1350) -> 还原成 (B,15,10,9)
            x = x.reshape(x.size(0), 15, 10, 9)
        # (B,15,10,9) -> (B,15,10,9) 已经是 channels-first
        x = x.to(next(self.parameters()).device)

        h = torch.relu(self.conv1(x))
        h = torch.relu(self.conv2(h))
        h = torch.relu(self.conv3(h))

        flat = h.reshape(h.size(0), -1)
        return self.policy_head(flat), self.value_head(flat).squeeze(1)

    def predict(self, x):
        """与 numpy 版接口一致: 输入单个样本, 返回 (probs(90,), float)。"""
        self.eval()
        with torch.no_grad():
            logits, value = self.forward(x)
            probs = torch.softmax(logits, dim=1)
        return probs[0].cpu().numpy(), float(value.reshape(-1)[0])

    def loss_and_grads(self, x, p_target, v_target, policy_weight=1.0, value_weight=1.0):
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
        for name, param in self.named_parameters():
            if name in grads:
                param.grad = grads[name].to(param.device)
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
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        return self.to(device)
