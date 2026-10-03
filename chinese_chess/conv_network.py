# -*- coding: utf-8 -*-
"""
卷积策略-价值网络 (纯 numpy)。
结构:
  输入 (B,15,10,9)
  -> Conv 3x3 (32 核, same padding) + ReLU      [局部棋形特征]
  -> 展平 -> FC 128 + ReLU
  -> 策略头 90 (softmax) / 价值头 1 (tanh)
用 im2col 把卷积转成矩阵乘, 反向同理, numpy 即可高效运行。
"""

import numpy as np

from encode import N_PLANES, HEIGHT, WIDTH, INPUT_SIZE, N_TARGETS

CONV_FILTERS = 32
FC_HIDDEN = 128


# ================= im2col 工具 =================
def im2col(x, k=3):
    """x: (B,C,H,W) -> col: (B, H*W, C*k*k), same padding。"""
    B, C, H, W = x.shape
    pad = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant')
    cols = np.empty((B, H * W, C * k * k), dtype=x.dtype)
    idx = 0
    for i in range(k):
        for j in range(k):
            patch = xp[:, :, i:i + H, j:j + W].reshape(B, C, H * W)
            cols[:, :, idx * C:(idx + 1) * C] = patch.transpose(0, 2, 1)
            idx += 1
    return cols


def col2im(col, x_shape, k=3):
    """im2col 的逆(对重叠处求和)。col:(B,H*W,C*k*k)->(B,C,H,W)。"""
    B, C, H, W = x_shape
    pad = k // 2
    xp = np.zeros((B, C, H + 2 * pad, W + 2 * pad), dtype=col.dtype)
    idx = 0
    for i in range(k):
        for j in range(k):
            patch = col[:, :, idx * C:(idx + 1) * C].transpose(0, 2, 1)
            xp[:, :, i:i + H, j:j + W] += patch.reshape(B, C, H, W)
            idx += 1
    return xp[:, :, pad:pad + H, pad:pad + W]


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


class ConvPolicyValueNet:
    name = 'conv'

    def __init__(self, filters=CONV_FILTERS, fc_hidden=FC_HIDDEN, seed=0):
        rng = np.random.default_rng(seed)
        self.filters, self.fc_hidden = filters, fc_hidden
        # 卷积权重: (C*k*k, F), 偏置 (F,)
        c_in = N_PLANES * 9
        conv_scale = np.sqrt(2.0 / c_in)
        flat = filters * HEIGHT * WIDTH

        self.params = {
            'Wc': (rng.standard_normal((c_in, filters)) *
                   conv_scale).astype(np.float32),
            'bc': np.zeros(filters, dtype=np.float32),
            'W1': (rng.standard_normal((flat, fc_hidden)) *
                   np.sqrt(2.0 / flat)).astype(np.float32),
            'b1': np.zeros(fc_hidden, dtype=np.float32),
            'Wp': (rng.standard_normal((fc_hidden, N_TARGETS)) *
                   np.sqrt(1.0 / fc_hidden)).astype(np.float32),
            'bp': np.zeros(N_TARGETS, dtype=np.float32),
            'Wv': (rng.standard_normal((fc_hidden, 1)) *
                   np.sqrt(1.0 / fc_hidden)).astype(np.float32),
            'bv': np.zeros(1, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    # ---------------- 前向 ----------------
    def forward(self, X):
        p = self.params
        col = im2col(X)              # (B,HW,C*9)
        zc = col @ p['Wc'] + p['bc']  # (B,HW,F)
        ac = np.maximum(zc, 0.0)      # ReLU

        B = X.shape[0]
        # 还原成 (B,F,H,W) 再展平, 保持通道顺序
        feat = ac.transpose(0, 2, 1).reshape(
            B, self.filters, HEIGHT, WIDTH)
        flat = feat.reshape(B, -1)

        z1 = flat @ p['W1'] + p['b1']
        a1 = np.maximum(z1, 0.0)
        logits = a1 @ p['Wp'] + p['bp']
        value = np.tanh(a1 @ p['Wv'] + p['bv']).squeeze(-1)

        cache = (X, col, zc, feat, flat, z1, a1)
        return logits, softmax(logits), value, cache

    def predict(self, x_flat):
        X = x_flat.reshape(1, N_PLANES, HEIGHT, WIDTH).astype(np.float32)
        _, probs, value, _ = self.forward(X)
        return probs[0], float(value[0])

    # ---------------- 损失与反向 ----------------
    def loss_and_grads(self, X, y_policy, y_value, value_weight=1.0):
        logits, probs, value, cache = self.forward(X)
        B = X.shape[0]
        p_true = np.clip(probs[np.arange(B), y_policy], 1e-12, 1.0)
        policy_loss = float(-np.log(p_true).mean())
        value_loss = float(((value - y_value) ** 2).mean())
        total_loss = policy_loss + value_weight * value_loss

        X_, col, zc, feat, flat, z1, a1 = cache
        p = self.params
        grads = {}

        dlogits = probs.copy()
        dlogits[np.arange(B), y_policy] -= 1.0
        dlogits /= B

        dvals = (2.0 * value_weight / B) * (value - y_value)
        dvals = (dvals * (1.0 - value ** 2)).reshape(B, 1)

        grads['Wp'] = a1.T @ dlogits
        grads['bp'] = dlogits.sum(axis=0)
        grads['Wv'] = a1.T @ dvals
        grads['bv'] = dvals.sum(axis=0)

        da1 = dlogits @ p['Wp'].T + dvals @ p['Wv'].T
        dz1 = da1 * (z1 > 0)
        grads['W1'] = flat.T @ dz1
        grads['b1'] = dz1.sum(axis=0)

        dflat = dz1 @ p['W1'].T     # (B, F*H*W)
        dfeat = dflat.reshape(B, self.filters, HEIGHT * WIDTH).transpose(0, 2, 1)
        dac = dfeat.reshape(B, HEIGHT * WIDTH, self.filters)
        dzc = dac * (zc > 0)

        # 卷积反向
        grads['Wc'] = np.einsum('bni,bnf->if', col, dzc)
        grads['bc'] = dzc.sum(axis=(0, 1))
        dcol = dzc @ p['Wc'].T       # (B,HW,C*9)
        dX = col2im(dcol, X.shape)
        grads['_dX'] = dX
        return total_loss, policy_loss, value_loss, grads

    # ---------------- Adam ----------------
    def apply_adam(self, grads, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k in self.params:
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.params[k] -= lr * mh / (np.sqrt(vh) + eps)

    def save(self, path):
        np.savez(path, **self.params)

    def load(self, path):
        data = np.load(path)
        self.filters = data['Wc'].shape[1]
        self.fc_hidden = data['W1'].shape[1]
        self.params = {k: data[k].astype(np.float32)
                       for k in ('Wc', 'bc', 'W1', 'b1', 'Wp', 'bp',
                                 'Wv', 'bv')}
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0
