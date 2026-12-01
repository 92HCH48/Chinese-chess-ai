# -*- coding: utf-8 -*-
"""检查「GPU混合」到底有没有在用 GPU。

跑法:
    python check_gpu.py

它会依次回答四件事:
  1. 这台机器上有哪些显卡(不是猜, 读 WMI)
  2. torch 自己怎么说(版本 / 编译的 CUDA / 能否用 cuda)
  3. 「GPU混合」实际把网络部署在哪个 device
  4. 网络推理:numpy 版 vs torch 版, 哪个更快(同样跑在 CPU 上时)

最后给一句结论。装 CUDA 之后可以再跑一次对照。
"""

import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

WEIGHTS = os.path.join(HERE, 'model', 'weights.npz')


def hr(title):
    print()
    print('=' * 72)
    print(title)
    print('=' * 72)


# ---------- 1) 机器上有什么显卡 ----------
hr('1) 这台机器的显示适配器 (Win32_VideoController)')
try:
    ps = ('Get-CimInstance Win32_VideoController | '
          'Select-Object Name, DriverVersion | Format-List')
    out = subprocess.run(['powershell', '-NoProfile', '-Command', ps],
                         capture_output=True, text=True, timeout=60)
    txt = (out.stdout or '').strip()
    if txt:
        for line in txt.splitlines():
            if line.strip():
                print('   ' + line.strip())
    else:
        print('   (没有读到)')
except Exception as e:
    print(f'   (查询失败: {type(e).__name__}: {e})')

try:
    nv = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                         '--format=csv,noheader'],
                        capture_output=True, text=True, timeout=30)
    if nv.returncode == 0 and nv.stdout.strip():
        print('   nvidia-smi: ' + nv.stdout.strip())
    else:
        print('   nvidia-smi: 不可用(没有 NVIDIA 驱动或没有 NVIDIA 显卡)')
except FileNotFoundError:
    print('   nvidia-smi: 未安装')
except Exception as e:
    print(f'   nvidia-smi: 调用失败 {type(e).__name__}')

# ---------- 2) torch 怎么说 ----------
hr('2) torch 的自我报告')
try:
    import torch
    print(f'   torch 版本        : {torch.__version__}')
    print(f'   编译时的 CUDA      : {torch.version.cuda or "无 (CPU-only 构建)"}')
    print(f'   是否支持 CUDA 构建  : {torch.backends.cuda.is_built()}')
    print(f'   cuda.is_available(): {torch.cuda.is_available()}')
    print(f'   GPU 数量           : {torch.cuda.device_count()}')
    # 常见的“装错了”的两种情况
    if not torch.backends.cuda.is_built():
        print('   -> 你装的是 CPU-only 的 torch; 就算有 N 卡也用不了, '
              '必须重装 CUDA 版')
    elif not torch.cuda.is_available():
        print('   -> torch 带 CUDA, 但当前看不到 GPU: 检查驱动 / '
              '是否被环境变量 CUDA_VISIBLE_DEVICES 屏蔽')
except ImportError:
    torch = None
    print('   torch 未安装 —— 「GPU混合」会自动回退成 CPU 混合模式')

# ---------- 3) GPU混合 实际部署到哪个 device ----------
hr('3) 「GPU混合」实际选中的 device')
device = None
if torch is not None:
    try:
        from gpu_player import pick_device
        device = pick_device()
        print(f'   pick_device() = {device!r}')
        if device == 'cpu':
            print('   -> 网络跑在 CPU 上。名字叫 GPU 混合, 实际没有用 GPU。')
        else:
            print('   -> 网络确实在 GPU 上。')
        probe = torch.zeros(4, device=device) + 1.0
        print(f'   张量能放到 {device} 上: 是 (值={probe.sum().item():.0f})')
    except Exception as e:
        print(f'   构造失败: {type(e).__name__}: {e}')

# ---------- 4) 推理延迟: numpy vs torch ----------
hr('4) 单次策略推理延迟 (同一台机器, 同一个棋盘)')
if not os.path.exists(WEIGHTS):
    print(f'   缺少权重文件: {WEIGHTS}')
else:
    from board import Board
    from encode import board_to_tensor, flatten_tensor
    x = flatten_tensor(board_to_tensor(Board()))
    N = 300

    # numpy 版
    try:
        from player import load_net
        import numpy as np
        net = load_net(WEIGHTS)
        xb = np.asarray(x, dtype=np.float32).reshape(1, -1)
        for _ in range(20):
            net.forward(xb)
        t0 = time.perf_counter()
        for _ in range(N):
            net.forward(xb)
        np_us = (time.perf_counter() - t0) / N * 1e6
        print(f'   numpy 前向 (混合模式用)   : {np_us:8.1f} us/次')
    except Exception as e:
        np_us = None
        print(f'   numpy 前向失败: {type(e).__name__}: {e}')

    # torch 版
    if torch is not None and device is not None:
        try:
            from gpu_player import load_gpu_net
            tnet, tdev, ttype = load_gpu_net(WEIGHTS, 'auto', device)
            t = torch.from_numpy(np.asarray(x)).float().unsqueeze(0).to(tdev)
            with torch.inference_mode():
                for _ in range(20):
                    tnet(t)
                t0 = time.perf_counter()
                for _ in range(N):
                    tnet(t)
                th_us = (time.perf_counter() - t0) / N * 1e6
            print(f'   torch 前向 (GPU混合用, 在 {tdev} 上): {th_us:8.1f} us/次')
            if np_us:
                ratio = th_us / np_us
                print(f'   -> torch 比 numpy {"慢" if ratio > 1 else "快"} '
                      f'{abs(ratio):.2f} 倍')
        except Exception as e:
            print(f'   torch 前向失败: {type(e).__name__}: {e}')

# ---------- 结论 ----------
hr('结论')
if torch is None:
    print('   「GPU混合」当前 = CPU 混合(没装 torch), 完全没有用到 GPU。')
elif device == 'cpu':
    print('   「GPU混合」当前跑在 CPU 上, 没有用 GPU。')
    print('   想让它在 GPU 上跑: 装带 CUDA 的 torch (GPU环境安装.bat),')
    print('   并且机器要有 NVIDIA 显卡。')
else:
    print(f'   「GPU混合」正在使用 GPU ({device})。')
