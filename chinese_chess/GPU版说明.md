# 中国象棋 GPU 版使用说明

## 一、这版做了什么

- 搜索框架与 CPU 加强版完全一致（深 Alpha-Beta、置换表、空着裁剪、
  静态搜索、检查延伸、PVS），战术强度相同；
- **GPU 只负责策略网络推理**：给安静走法排序时提供"大师偏好"，
  计算在 N 卡上完成，比 numpy 快很多；
- 叶节点仍用手工评估（棋谱训练只训了策略，价值头不可信，不使用）；
- **自动复用 CPU 训练成果**：会把 `model/weights.npz`（90 局宝宝杯
  大师谱学出的权重）实时转成 GPU 张量，无需在显卡上重新训练。

> 说明：象棋搜索的主要耗时在 CPU 上的走法生成与递归，GPU 加速的是
> 每个节点的网络推理。因此 GPU 版相比 CPU 混合版有明显提升，但不是
> "全程都在显卡上跑"；搜索深度仍受 CPU 单核速度影响。

## 二、环境准备（只需一次）

1. 电脑有 NVIDIA 显卡并装好驱动；
2. 双击 **GPU环境安装.bat**，自动安装 CUDA 版 PyTorch；
3. 安装结束会打印 `CUDA available: True` 和显卡名，即成功。
   - 若显示 False，对弈会自动回退到 CPU，仍可运行，只是慢。

## 三、开始对弈

1. 双击 **启动象棋.bat**（或 `python main.py`）；
2. AI 模式选择 **GPU混合智能(需N卡)**；
3. 默认深度上限 8、每步思考 20 秒，可在 `gui.py` 中调整：

```python
player = GpuHybridAI('model/weights.npz', level='hard',
                     max_depth=8, time_ms=20000)
```

- `time_ms`：每步最多思考毫秒，调大更深、调小更快；
- `max_depth`：深度上限。

## 四、文件清单

| 文件 | 作用 |
|------|------|
| gpu_player.py | GPU 玩家：权重转换 + CUDA 网络 + 强搜索 |
| torch_network.py | PyTorch 全连接策略网络 |
| torch_conv_network.py | PyTorch 卷积策略网络 |
| torch_train.py | GPU 训练脚本（蒸馏/自对弈） |
| GPU环境安装.bat | 一键安装 CUDA 版 PyTorch |
| model/weights.npz | CPU 棋谱训练权重（自动转换使用） |
