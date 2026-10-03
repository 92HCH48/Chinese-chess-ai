# -*- coding: utf-8 -*-
"""读取 model/curve.json, 生成单文件训练可视化 HTML (内联SVG, 无外部依赖)。"""

import json
import os

CURVE = 'model/curve.json'
OUT = '训练过程可视化.html'


def polyline(values, w, h, pad=34, ymin=None, ymax=None):
    if ymin is None:
        ymin = min(values)
    if ymax is None:
        ymax = max(values)
    if ymax == ymin:
        ymax = ymin + 1e-6
    n = len(values)

    def X(i):
        return pad + (w - 2 * pad) * i / (n - 1)

    def Y(v):
        return h - pad - (h - 2 * pad) * (v - ymin) / (ymax - ymin)

    pts = ' '.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(values))
    # 面积填充
    area = (f'{pad},{h-pad} ' + pts +
            f' {w-pad},{h-pad}')
    last_dot = (X(n - 1), Y(values[-1]))
    return pts, area, last_dot, ymin, ymax


def chart_svg(title, values, color, w=520, h=230, fmt='{:.3f}', note=''):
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
    c = json.load(open(CURVE, encoding='utf-8'))
    charts = ''.join([
        chart_svg('总训练损失', c['train_loss'], '#c62828',
                  fmt='{:.2f}',
                  note='策略交叉熵 + 价值均方误差, 衡量网络整体学习程度'),
        chart_svg('策略损失（走子）', c['policy_loss'], '#1565c0',
                  fmt='{:.2f}',
                  note='模仿老师走法的交叉熵, 越低走子越接近老师'),
        chart_svg('价值损失（胜率预测）', c['value_loss'], '#2e7d32',
                  fmt='{:.3f}',
                  note='网络对局面胜负判断的均方误差'),
        chart_svg('验证集策略命中率', c['val_policy_acc'], '#6a1b9a',
                  fmt='{:.2f}',
                  note='未参与训练的数据上, 网络首选与老师一致的比例'),
        chart_svg('验证集价值误差', c['val_value_mae'], '#ef6c00',
                  fmt='{:.2f}',
                  note='胜率预测的平均绝对误差, 越低判断越准'),
    ])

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
  <p>策略-价值网络通过知识蒸馏学习搜索引擎的走法与判断 · 共训练 {c['epoch'][-1]} 轮</p>
</header>
<div class="wrap">
  <div class="stats">
    <div class="stat"><div class="k">总损失</div>
      <div class="v">{c['train_loss'][-1]:.2f}</div>
      <div class="d up">▼ 从 {c['train_loss'][0]:.2f} 下降 {((c['train_loss'][0]-c['train_loss'][-1])/c['train_loss'][0]*100):.0f}%</div></div>
    <div class="stat"><div class="k">验证策略命中率</div>
      <div class="v">{c['val_policy_acc'][-1]*100:.0f}%</div>
      <div class="d up">▲ 从 {c['val_policy_acc'][0]*100:.0f}% 提升</div></div>
    <div class="stat"><div class="k">验证价值误差</div>
      <div class="v">{c['val_value_mae'][-1]:.2f}</div>
      <div class="d up">▼ 从 {c['val_value_mae'][0]:.2f} 降低</div></div>
    <div class="stat"><div class="k">训练轮数</div>
      <div class="v">{c['epoch'][-1]}</div>
      <div class="d">小批量 Adam 优化</div></div>
  </div>
  <div class="grid">
    {charts}
  </div>
  <footer>数据由实际训练自动记录 · 图表为真实曲线，非示意</footer>
</div>
</body>
</html>'''

    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(html)
    print('生成', OUT, os.path.getsize(OUT), '字节')


if __name__ == '__main__':
    main()
