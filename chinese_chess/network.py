# -*- coding: utf-8 -*-
"""
numpy 实现的小型「策略-价值网络」(Policy-Value Network)。
结构:
  输入 1350
  -> FC 256 + ReLU
  -> FC 128 + ReLU
  -> 两个头:
       policy head: FC 90  (softmax 交叉熵)
       value  head: FC 1   (tanh, MSE)
损失 = policy损失 + value_weight * value损失
权重用 He 初始化; Adam 优化器。纯 numpy, 训练与推理无需深度学习框架。
"""

import os

import numpy as np

from encode import INPUT_SIZE, N_TARGETS

HIDDEN1 = 256
HIDDEN2 = 128


def he_init(fan_in, fan_out, rng):
    return (rng.standard_normal((fan_in, fan_out))
            * np.sqrt(2.0 / fan_in)).astype(np.float32)


class PolicyValueNet:
    def __init__(self, h1=HIDDEN1, h2=HIDDEN2, seed=0):
        rng = np.random.default_rng(seed)
        self.h1, self.h2 = h1, h2
        self.params = {
            'W1': he_init(INPUT_SIZE, h1, rng),
            'b1': np.zeros(h1, dtype=np.float32),
            'W2': he_init(h1, h2, rng),
            'b2': np.zeros(h2, dtype=np.float32),
            'Wp': he_init(h2, N_TARGETS, rng),
            'bp': np.zeros(N_TARGETS, dtype=np.float32),
            'Wv': he_init(h2, 1, rng),
            'bv': np.zeros(1, dtype=np.float32),
        }
        self._init_adam()

    # ---------------- 前向传播 ----------------
    def forward(self, X):
        p = self.params
        z1 = X @ p['W1'] + p['b1']
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ p['W2'] + p['b2']
        a2 = np.maximum(z2, 0.0)
        logits = a2 @ p['Wp'] + p['bp']
        value = np.tanh(a2 @ p['Wv'] + p['bv']).squeeze(-1)
        cache = (X, z1, a1, z2, a2)
        probs = softmax(logits)
        return logits, probs, value, cache

    # ---------------- 推理(单局面) ----------------
    def predict(self, x_flat):
        X = x_flat.reshape(1, -1)
        _, probs, value, _ = self.forward(X)
        return probs[0], float(value[0])

    # ---------------- 损失与反向传播 ----------------
    def loss_and_grads(self, X, y_policy, y_value, value_weight=1.0):
        logits, probs, value, cache = self.forward(X)
        B = X.shape[0]

        # ---- 策略损失: softmax 交叉熵 ----
        p_true = probs[np.arange(B), y_policy]
        p_true = np.clip(p_true, 1e-12, 1.0)
        policy_loss = float(-np.log(p_true).mean())

        # ---- 价值损失: MSE ----
        value_loss = float(((value - y_value) ** 2).mean())
        total_loss = policy_loss + value_weight * value_loss

        # ---- 反向传播 ----
        grads = {}
        # softmax-CE 梯度
        dlogits = probs.copy()
        dlogits[np.arange(B), y_policy] -= 1.0
        dlogits /= B

        # tanh-MSE 梯度
        dvals = (2.0 * value_weight / B) * (value - y_value)
        dvals = (dvals * (1.0 - value ** 2)).reshape(B, 1)

        X_, z1, a1, z2, a2 = cache
        p = self.params

        grads['Wp'] = a2.T @ dlogits
        grads['bp'] = dlogits.sum(axis=0)

        grads['Wv'] = a2.T @ dvals
        grads['bv'] = dvals.sum(axis=0)

        da2 = dlogits @ p['Wp'].T + dvals @ p['Wv'].T
        dz2 = da2 * (z2 > 0)

        grads['W2'] = a1.T @ dz2
        grads['b2'] = dz2.sum(axis=0)

        da1 = dz2 @ p['W2'].T
        dz1 = da1 * (z1 > 0)

        grads['W1'] = X_.T @ dz1
        grads['b1'] = dz1.sum(axis=0)

        return total_loss, policy_loss, value_loss, grads

    # ---------------- Adam ----------------
    def _init_adam(self):
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t_step = 0
        self.adam_restored = False

    def apply_adam(self, grads, lr=1e-3, beta1=0.9, beta2=0.999,
                   eps=1e-8):
        self.t_step += 1
        t = self.t_step
        for k in self.params:
            g = grads[k]
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * (g * g)
            mhat = self.m[k] / (1 - beta1 ** t)
            vhat = self.v[k] / (1 - beta2 ** t)
            self.params[k] -= lr * mhat / (np.sqrt(vhat) + eps)

    # ---------------- 权重存取 ----------------
    # Adam 的动量/二阶矩另存成一个同名的 .adam.npz 边车文件:
    #   - 主权重仍是 1.5 MB, 界面加载时不用白读 3 MB 优化器状态;
    #   - 但"继续训练"必须能恢复它。否则优化器从零开始, 第一步更新会退化成
    #     lr*sign(g) 打在所有参数上, 把已经收敛的模型一步打崩 —— 实测接续训练
    #     时策略损失从 0.147 瞬间跳到 5.51(比随机 ln90≈4.50 还差), 之后 100 轮
    #     都没能回到原水平。
    def save(self, path):
        np.savez(path, **self.params)
        opt = {'adam_t': np.array([self.t_step], dtype=np.int64)}
        for k, v in self.m.items():
            opt['adam_m_' + k] = v
        for k, v in self.v.items():
            opt['adam_v_' + k] = v
        try:
            np.savez(path + '.adam.npz', **opt)
        except Exception:
            pass

    def load(self, path):
        data = np.load(path)
        h1 = data['W1'].shape[1]
        h2 = data['W2'].shape[1]
        self.h1, self.h2 = h1, h2
        self.params = {k: data[k].astype(np.float32)
                       for k in ('W1', 'b1', 'W2', 'b2', 'Wp', 'bp',
                                 'Wv', 'bv')}
        self._init_adam()
        side = path + '.adam.npz'
        if os.path.exists(side):
            try:
                o = np.load(side)
                self.m = {k: o['adam_m_' + k].astype(np.float32)
                          for k in self.params}
                self.v = {k: o['adam_v_' + k].astype(np.float32)
                          for k in self.params}
                self.t_step = int(o['adam_t'][0])
                self.adam_restored = True
            except Exception:
                self._init_adam()
        return self


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)
