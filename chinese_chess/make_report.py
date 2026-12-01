# -*- coding: utf-8 -*-
"""
读取 model/ 下的训练曲线 JSON，生成单文件训练可视化 HTML (内联 SVG, 无外部依赖)。
自动检测：curve.json / kifu_curve.json / self_play_curve.json
兼容字段名：val_acc / val_policy_acc / val_value_mae / policy_loss / value_loss
"""

import json
import os
import glob
from datetime import datetime

MODEL_DIR = 'model'
OUT = '训练过程可视化.html'


def find_curve_file():
    """按优先级查找曲线文件：curve.json > kifu_curve.json > self_play_curve.json"""
    for name in ['curve.json', 'kifu_curve.json', 'self_play_curve.json']:
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(path):
            return path, name
    return None, None


def normalize_curve(c):
    """统一字段名，兼容不同训练脚本的输出"""
    def clean(seq):
        # 老曲线补段时会填 None, 画图和统计都必须跳过
        return [x for x in (seq or []) if isinstance(x, (int, float))]

    # 优先用"只看合法着法"的命中率。
    # val_acc 是在全部 90 个目的格子上算的, 把大量根本走不到的格子也算成错误,
    # 会系统性低估真实水平(同一模型实测: val_acc 23% vs 合法 30%)。
    acc = c.get('val_acc_masked')
    if not clean(acc):
        acc = c.get('val_policy_acc',
                    c.get('val_acc', c.get('val_policy_accuracy', [])))
        acc_kind = 'raw'
    else:
        acc_kind = 'masked'
    top3 = c.get('val_top3_masked')
    if not clean(top3):
        top3 = c.get('val_top3', [])

    out = {
        'epoch': clean(c.get('epoch', [])),
        'train_loss': clean(c.get('train_loss', c.get('loss', []))),
        'policy_loss': clean(c.get('policy_loss', c.get('train_loss', []))),
        'value_loss': clean(c.get('value_loss', c.get('vloss', []))),
        'val_policy_acc': clean(acc),
        'val_top3': clean(top3),
        'acc_kind': acc_kind,
        'val_value_mae': clean(c.get('val_value_mae',
                                     c.get('val_value_error',
                                           c.get('val_vloss', [])))),
    }
    # 如果 train_loss 和 policy_loss 是同一个数据，复制一份
    if not out['policy_loss'] and out['train_loss']:
        out['policy_loss'] = out['train_loss']
    return out


def polyline(values, w, h, pad=34, ymin=None, ymax=None):
    if not values:
        return '', '', (0, 0), 0, 1
    if ymin is None:
        ymin = min(values)
    if ymax is None:
        ymax = max(values)
    if ymax == ymin:
        ymax = ymin + 1e-6
    n = len(values)

    def X(i):
        return pad + (w - 2 * pad) * i / max(1, n - 1)

    def Y(v):
        return h - pad - (h - 2 * pad) * (v - ymin) / (ymax - ymin)

    pts = ' '.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(values))
    area = (f'{pad},{h-pad} ' + pts + f' {w-pad},{h-pad}')
    last_dot = (X(n - 1), Y(values[-1]))
    return pts, area, last_dot, ymin, ymax


def chart_svg(title, values, color, w=520, h=230, fmt='{:.3f}', note=''):
    if not values:
        return f'''
    <div class="card">
      <div class="chart-head">
        <h3>{title}</h3>
        <span class="badge" style="background:#ccc1;color:#666">无数据</span>
      </div>
      <p class="note">该指标未记录</p>
    </div>'''
    
    pts, area, (dx, dy), ymin, ymax = polyline(values, w, h)
    n = len(values)
    grid = ''
    for frac in (0, 0.25, 0.5, 0.75, 1):
        gy = h - 34 - (h - 68) * frac
        gv = ymin + (ymax - ymin) * frac
        grid += (f'<line x1="34" y1="{gy:.0f}" x2="{w-34}" y2="{gy:.0f}" '
                 f'stroke="#ece7db" stroke-width="1"/>')
        grid += (f'<text x="6" y="{gy+4:.0f}" class="ax">{fmt.format(gv)}</text>')
    return f'''
    <div class="card">
      <div class="chart-head">
        <h3>{title}</h3>
        <span class="badge" style="background:{color}1a;color:{color}">
          末值 {fmt.format(values[-1])}</span>
      </div>
      <svg viewBox="0 0 {w} {h}" width="100%" preserveAspectRatio="xMidYMid meet"
        role="img" aria-label="{title}曲线图">
        {grid}
        <polygon points="{area}" fill="{color}" opacity="0.08"/>
        <polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"
          stroke-linejoin="round" stroke-linecap="round"/>
        <circle cx="{dx:.1f}" cy="{dy:.1f}" r="4" fill="{color}"/>
        <text x="{w-40}" y="{h-12}" class="ax">epoch {n}</text>
      </svg>
      <p class="note">{note}</p>
    </div>'''


def main():
    print('[可视化脚本 v3 启动] 如果你看到这行，说明你已经在用新脚本')
    path, name = find_curve_file()
    if not path:
        print(f'[错误] 在 {MODEL_DIR}/ 下找不到 curve.json / kifu_curve.json / self_play_curve.json')
        return
    
    print(f'[可视化] 读取 {name} ({os.path.getsize(path)} 字节)')
    c = json.load(open(path, encoding='utf-8'))
    c = normalize_curve(c)
    
    n_epochs = len(c['epoch'])
    if n_epochs == 0:
        print('[警告] 训练数据为空')
        return
    
    print(f'[可视化] 共 {n_epochs} 个 epoch')
    print(f'  最后 train_loss: {c["train_loss"][-1]:.4f}' if c['train_loss'] else '  无 train_loss')
    print(f'  最后 val_acc: {c["val_policy_acc"][-1]:.4f}' if c['val_policy_acc'] else '  无 val_acc')
    
    charts = ''.join([
        chart_svg('总训练损失', c['train_loss'], '#c62828',
                  fmt='{:.2f}',
                  note='策略交叉熵 + 价值均方误差，衡量网络整体学习程度'),
        chart_svg('策略损失（走子）', c['policy_loss'], '#1565c0',
                  fmt='{:.2f}',
                  note='模仿老师走法的交叉熵，越低走子越接近老师'),
        chart_svg('价值损失（胜率预测）', c['value_loss'], '#2e7d32',
                  fmt='{:.3f}',
                  note='网络对局面胜负判断的均方误差'),
        chart_svg('验证集策略命中率', c['val_policy_acc'], '#6a1b9a',
                  fmt='{:.2%}',
                  note='未参与训练的数据上，网络首选与老师一致的比例'),
        chart_svg('验证集价值误差', c['val_value_mae'], '#ef6c00',
                  fmt='{:.2f}',
                  note='胜率预测的平均绝对误差，越低判断越准'),
    ])

    # 计算统计数据
    first_loss = c['train_loss'][0] if c['train_loss'] else 0
    last_loss = c['train_loss'][-1] if c['train_loss'] else 0
    loss_drop = ((first_loss - last_loss) / first_loss * 100) if first_loss > 0 else 0
    
    first_acc = c['val_policy_acc'][0] if c['val_policy_acc'] else 0
    last_acc = c['val_policy_acc'][-1] if c['val_policy_acc'] else 0
    
    first_vmae = c['val_value_mae'][0] if c['val_value_mae'] else 0
    last_vmae = c['val_value_mae'][-1] if c['val_value_mae'] else 0
    last_top3 = c['val_top3'][-1] if c['val_top3'] else 0

    # 没有数据就直说, 不要拿 0.00 冒充"降低到 0"
    if c['val_value_mae']:
        vmae_card = (f'<div class="stat"><div class="k">验证价值误差</div>'
                     f'<div class="v">{last_vmae:.2f}</div>'
                     f'<div class="d up">▼ 从 {first_vmae:.2f} 降低</div></div>')
    else:
        vmae_card = ('<div class="stat"><div class="k">验证价值误差</div>'
                     '<div class="v">—</div>'
                     '<div class="d">本次训练没有价值头数据</div></div>')
    acc_tail = f' top3 {last_top3*100:.0f}%' if last_top3 else ''
    # 指标口径必须写清楚: "只看合法着法" 和 "全部 90 格" 差 7 个百分点以上,
    # 而历史曲线里只有后者。不能都叫"验证命中率"。
    if c.get('acc_kind') == 'masked':
        acc_label = '验证命中率(只看合法着法)'
        acc_note = f'▲ 从 {first_acc*100:.0f}% 提升{acc_tail}'
        acc_warn = ''
    else:
        acc_label = '验证命中率(全部 90 格)'
        acc_note = f'▲ 从 {first_acc*100:.0f}% 提升{acc_tail}'
        acc_warn = ('<div class="d" style="color:#b45309">'
                    '这份曲线记录时还没有"只看合法着法"的口径, '
                    '该口径会把大量走不到的格子算成错误, 系统性偏低</div>')
    # 说明这份曲线是哪种训练, 别一律写成"蒸馏"
    if name == 'kifu_curve.json':
        src_note = '用大师棋谱做监督学习(预测棋谱里实际走的那一步)'
    elif name == 'self_play_curve.json':
        src_note = '自对弈强化学习'
    else:
        src_note = '策略-价值网络通过知识蒸馏学习搜索引擎的走法与判断'

    html = f'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>中国象棋 AI · 训练过程可视化</title>
<style>
  :root {{ --ink:#3a2a17; --muted:#8a7d68; --line:#e8e1d3; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:"Microsoft YaHei",-apple-system,"PingFang SC",
    sans-serif; color:var(--ink); background:#f6f1e7; }}
  header {{ background:linear-gradient(120deg,#5b3a1a,#8a5a2b); color:#fff;
    padding:34px 40px; }}
  header h1 {{ margin:0 0 6px; font-size:26px; }}
  header p {{ margin:0; opacity:.85; font-size:14px; }}
  .wrap {{ max-width:1140px; margin:0 auto; padding:26px 20px 50px; }}
  .stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
    gap:14px; margin:22px 0; }}
  .stat {{ background:#fff; border:1px solid var(--line); border-radius:14px;
    padding:16px 18px; }}
  .stat .k {{ font-size:12px; color:var(--muted); }}
  .stat .v {{ font-size:24px; font-weight:700; margin-top:4px; }}
  .stat .d {{ font-size:12px; margin-top:4px; }}
  .up {{ color:#2e7d32; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(330px,1fr));
    gap:18px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:14px;
    padding:16px 18px 8px; }}
  .chart-head {{ display:flex; justify-content:space-between; align-items:center; }}
  .chart-head h3 {{ margin:0; font-size:15px; }}
  .badge {{ font-size:12px; padding:3px 10px; border-radius:20px; font-weight:600; }}
  .ax {{ font-size:10px; fill:#a99c86; }}
  .note {{ font-size:12px; color:var(--muted); margin:6px 2px 10px; }}
  footer {{ text-align:center; color:var(--muted); font-size:12px; margin-top:30px; }}
  @media print {{
    header {{ -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
    .card,.stat {{ break-inside:avoid; }}
  }}
</style>
</head>
<body>
<header>
  <h1>中国象棋人机对弈 · 神经网络训练过程</h1>
  <p>数据来源：{name} · {src_note} · 共训练 {c['epoch'][-1]} 轮</p>
</header>
<div class="wrap">
  <div class="stats">
    <div class="stat"><div class="k">总损失</div>
      <div class="v">{last_loss:.2f}</div>
      <div class="d up">▼ 从 {first_loss:.2f} 下降 {loss_drop:.0f}%</div></div>
    <div class="stat"><div class="k">{acc_label}</div>
      <div class="v">{last_acc*100:.0f}%</div>
      <div class="d up">{acc_note}</div>{acc_warn}</div>
    {vmae_card}
    <div class="stat"><div class="k">训练轮数</div>
      <div class="v">{c['epoch'][-1]}</div>
      <div class="d">小批量 Adam 优化</div></div>
  </div>
  <div class="grid">
    {charts}
  </div>
  <footer>数据由实际训练自动记录 · 图表为真实曲线，非示意 · 生成时间 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</footer>
</div>
</body>
</html>'''

    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'[完成] 已生成 {OUT} ({os.path.getsize(OUT)} 字节)')
    print(f'[完成] 文件完整路径: {os.path.abspath(OUT)}')

    # 自动用默认浏览器打开
    import webbrowser
    webbrowser.open('file:///' + os.path.abspath(OUT).replace('\\', '/'))


if __name__ == '__main__':
    main()
