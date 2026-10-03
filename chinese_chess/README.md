# 中国象棋人机对弈（混合智能版）

智能硬件大赛参赛作品。纯软件，人机对弈。融合**博弈搜索**与**神经网络**，
并提供三种 AI 模式同台对比。

## 运行

- Windows：双击 `启动象棋.bat`
- 或命令行：`python main.py`（界面）/ `python gui.py`

依赖：Python 3.10+。界面用标准库 tkinter，无需安装；
神经网络推理需要 numpy（`pip install numpy`）。

## 三种 AI 模式

| 模式 | 原理 | 特点 |
| --- | --- | --- |
| 纯搜索 | Alpha-Beta 剪枝 + 迭代加深 + 置换表 + 杀手走法 + 历史启发 + 空着裁剪 | 棋力稳定，即开即用 |
| 纯神经网络 | 策略-价值网络直接决策 | 推理极快，棋力取决于训练 |
| 混合智能 | 网络策略引导走法排序 + 网络/手工融合叶评估 | AlphaZero 核心思想 |

## 文件结构

- `board.py`：规则引擎（七种棋子、将军/将杀/困毙、白脸将等）
- `ai.py`：搜索引擎 ChessAI
- `evaluate.py`：棋子价值 + 位置价值表
- `notation.py`：中文棋谱（炮二平五）
- `encode.py`：棋盘 → 15×10×9 张量
- `network.py`：全连接策略-价值网络（纯 numpy）
- `conv_network.py`：卷积策略-价值网络（im2col，纯 numpy）
- `generate_data.py`：搜索引擎自对弈，蒸馏数据生成
- `train.py`：网络训练（`--net fc/conv`）
- `player.py`：三模式决策器与 `make_player`
- `match.py`：模式间棋力对打、胜率统计
- `node_efficiency.py`：走法排序的节点效率诊断
- `make_report.py` → `训练过程可视化.html`：训练曲线

## 复现实验流程

```bash
python generate_data.py --games 40 --time-ms 60 --out data/distill.npz
python train.py --data data/distill.npz --net conv --epochs 35
python match.py --games 8
python make_report.py
```

## 关键实验结论

1. 样本量 2500→10000 并加宽网络，验证策略命中率约 19%→40%。
2. 纯网络学生难以超越搜索老师——蒸馏上限受老师棋力制约。
3. 网络排序在战术复杂局面可显著减少搜索节点，但在弱网络下不稳定。
