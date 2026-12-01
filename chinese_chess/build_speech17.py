# -*- coding: utf-8 -*-
"""生成 17 页版五分钟讲稿（Word）。

与 slides/中国象棋AI_博弈论小组_5分钟.pptx（17 页）一一对应。
时间轴由【必说】字数反算：PACE 字/分，逐页累计，写回页眉与 PPT 备注。
"""

import os
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

OUT = r'D:\中国象棋_GPU版_难度梯度\slides\讲稿_中国象棋AI_5分钟.docx'
FONT = '微软雅黑'
PACE = 300.0          # 字/分（正常偏快的讲稿语速）
PACE_SLOW = 270.0     # 字/分（稳一点、带停顿）


def set_style_font(style, name=FONT, size=None, bold=None):
    style.font.name = name
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        from docx.oxml import OxmlElement
        rfonts = OxmlElement('w:rFonts')
        rpr.append(rfonts)
    for attr in ('w:eastAsia', 'w:ascii', 'w:hAnsi'):
        rfonts.set(qn(attr), name)


def set_run_font(run, name=FONT):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        from docx.oxml import OxmlElement
        rfonts = OxmlElement('w:rFonts')
        rpr.append(rfonts)
    for attr in ('w:eastAsia', 'w:ascii', 'w:hAnsi'):
        rfonts.set(qn(attr), name)


DISCIPLINE = [
    ('只强调三个数字',
     '37.5%（排局正解首着）、6.2% → 20.9%（只修数据）、100 手 → 24 手（残局收尾）。'
     '数字一多，听众一个都记不住。'),
    ('关键名词不能说错',
     '排局（不是残局）、静态搜索、置换表、后期着法削减、负极大值、过参数化、'
     '极大极小搜索、期望窗口、过河兵、位置价值表。'),
    ('不要承诺棋力',
     '全篇一次都不要说“我们的 AI 很强”。可以说“我们的每个结论都有数”。'),
    ('两个深度数字必须分开说',
     '上限是 8 层；2500 毫秒的短预算下实际只到 5 层。混为一谈会当场被问住。'),
    ('七张图页只讲两句话',
     '第 7、8、10、11、12、13、14 页是图。不要念图里的字，'
     '每页给一句“这是什么”、一句“所以说明什么”。'),
    ('演示时别让屏幕打脸',
     '想展示 8 层，就用「混合 / 大师」并载入中局或残局局面；'
     '不要拿「GPU混合」演示还声称 8 层，它开局因为 torch 开销只到 6 层。'),
]

# (页号, 标题, 动作, 必说, 补充, 是否图页)
SECTIONS = [
    (1, '标题', ['站定，先不要点鼠标。'],
     ['各位老师好，我们是博弈论小组，做的是定盘星——一个中国象棋人机对弈引擎。'],
     None, False),

    (2, '分隔：实现方案总览', None,
     ['先用二十秒讲清它怎么搭。'], None, False),

    (3, '零和博弈的五层解法', None,
     ['象棋是两人零和、完全信息博弈，标准解法就是极大极小搜索；完整算不下去，'
      '真正干活的是 α-β 剪枝。',
      '系统五层：规则、搜索、评估、对弈，还有一个这轮才用起来的数据层——'
      '一千零九十五局棋谱。',
      '主线只有一句：棋力靠深度，深度靠 nps；但这条主线只解释一半。'],
     ['被问各层细节：规则层有着法生成、合法性、飞将、三次重复判和、Zobrist 增量哈希；'
      '搜索层有负极大值、α-β、主要变例搜索、置换表、空着裁剪、后期着法削减、'
      '静态搜索、迭代加深；评估层有子力、位置价值表、机动性、将帅安全、'
      '过河兵奖励、车占道、马活动度、入侵压力，并按大子数分阶段。'], False),

    (4, '分隔：演示、实现与关键发现', None,
     ['下面直接看东西。'], None, False),

    (5, '演示：五个看点',
     ['双击 启动象棋.bat，等棋盘出来。',
      '点“新局”，难度选「进阶」，模式选「纯搜索」，走一步，让 AI 回一手。',
      '手指指向右下角那三个数。'],
     ['界面四种模式、三个难度。入门档不是把搜索调浅，而是额外加 35% 概率故意走软手——'
      '只有对手真会失误，初学者才有赢面，这是博弈设计。',
      '右边深度、节点、耗时这三个数，是我们所有优化的落点；'
      '开局有棋谱开局库托底，前十二手不耗搜索。'],
     ['深度口径：大师档上限，纯搜索 5 / 混合 8 / GPU混合 8。'
      '要展示 8 层就用「混合 / 大师」加中局或残局局面。'], False),

    (6, '关键实现：两处搜索提速', None,
     ['只做两处加速，但每处都有裁决标准。',
      '第一处王位增量缓存：攻击判断每节点要调六次多，原来每次全盘扫九十格找将，'
      '改成走子时增量维护王位，这个开销就没了。',
      '第二处把热路径上的字符串操作换成预计算表。',
      '规矩是：语义等价的改动，节点数必须一个不差。'],
     ['被问“为什么不用更激进的剪枝”：每加一个剪枝都要能证明它不改变搜索结果，'
      '判据就是节点数——等价改动必须完全一致。'], False),

    (7, 'perft：为什么敢说着法生成是对的', None,
     ['第一个外部标准是 perft：从开局逐层数合法着法总数，这串数字是象棋界公认值。',
      '一到四层 44、1920、79666、3290240，我们逐位对得上——'
      '这是改着法生成时的硬门槛。'],
     ['被问这段代码在干么：递归 make_move / undo_move，把每层合法着法数量累加，'
      '最后与 KNOWN 里硬编码的公认值断言比较；depth 4 需设 CHESS_PERFT_DEEP=1。'],
     True),

    (8, '排局测试：1,094 道古谱，一条命令复现', None,
     ['第二个外部标准是古谱排局：一千零九十四道题，题目是古人出的，每题自带正解，'
      '我们做成了一条可复现的命令。',
      '这一屏就是真实输出：纯搜索 37.5%，混合 37.5%——加网络一个点没动；'
      '纯网络 10%，而随机是 2%。'],
     ['排局口径：37.5% 是保守下界。同题可能还有别的首着能赢（会被判错），'
      '古谱里也混着少量“红先和”。命令：python bench_endgame.py --sample 120 --time-ms 400'],
     True),

    (9, '验证：内部 A/B 与体感', None,
     ['剩下是内部 A/B：王位缓存快 1.26 倍，而节点数、着法、分数完全不变；'
      '攻击判断单函数 1.70 倍，12.4 万次穷举零差异。',
      '合起来 nps 从两万到两万七；体感上，混合大师开局第一步从 107 秒降到 66 秒。'],
     ['深度两个数别混：上限 8 层，混合大师真能到 8——中局几秒、开局 66 秒；'
      '2500ms 短预算下实际只到 5 层，纯搜索档位上限就是 5；放开到 12 层中局 11 层。'], False),

    (10, '发现一：加不加网络，排局命中率没区别', None,
     ['第一个发现反直觉：我们以为网络是亮点，一测不是。',
      '前三个模式几乎一模一样：37.5、37.5、36.7。所以差别全在深度上限和时间预算，'
      '不在网络。',
      '说白了，我们用自己的数据否掉了自己的卖点。'],
     ['不要说网络“没用”。准确说法：在当前数据量和目标表示下，它的贡献在噪声范围内。'
      '网络真正生效的地方只有开局库——2,133 个局面，覆盖开局 12 手。'], True),

    (11, '发现二：修数据 3.4 倍，换架构 0.5 个点', None,
     ['为搞清网络差在哪，做了两组对照。',
      '第一组只修数据管线、不换架构：同一排局指标从 6.2% 涨到 20.9%，三点四倍。',
      '第二组换卷积网，同数据同轮数：21.4%，只差五道题，是噪声；'
      '而卷积训练慢 2.7 倍、推理慢 4.9 倍。',
      '杠杆在数据，不在结构。'],
     ['为什么加参数也没用：39 万参数配 5.3 万局面，是 7.4 倍过参数化；'
      '更根本的是 90 路“目标格”有歧义——同一格可能一到八种走法，结构上区分不了。'
      '下一步是 90×90 from-to。'], True),

    (12, '发现三：必胜的棋为什么赢不下来', None,
     ['第三个发现用户能直接感受到：必胜的棋赢不下来。',
      '车兵对士象全理论上必胜，它走一百手没赢。我们拆开两个嫌疑——'
      '六层不变，只切网络权重：关掉网络二十四手就赢，开启网络一百手赢不下来。',
      '根因不是深度，是排序偏置经后期着法削减，把真正的赢法裁掉了。'],
     ['说法要准：不是“网络错了”，是“它的先验来自错误的局面分布”——'
      '它是用大师棋谱训的，几乎全是开局中局。'], True),

    (13, '修复只有一处判定 + 一处提前返回', None,
     ['修复就两处。',
      '上半屏是判定：数盘面子数，超过十四子才认为网络有参考价值。',
      '下半屏是在排序入口提前返回，网络不可用就走纯 CPU 排序。',
      '一百手变二十四手，开局照旧用网络。'],
     ['真实文件与行号：ai.py 的 _net_useful()；player.py:137 与 gpu_player.py:154 '
      '的门控行，两处逻辑一致。'], True),

    (14, '负结果之一：GPU 其实没用上', None,
     ['第三个负结果：GPU 其实没用上。机器上有 5070，但 torch 是 CPU-only 构建。',
      '装上也不会更强——网络只有两层、单次推理四十六微秒。'],
     ['python check_gpu.py 一条命令复现这份报告。'], True),

    (15, '边界与负结果：还有三条没做成的', None,
     ['另外两件没做成的、一件不知道的：',
      '期望窗口省 40% 节点，但根节点口径有问题会把搜索带偏，我回退了；'
      '冷启动续训会毁模型，改成默认中止；',
      '还有一件我们不知道——自己绝对多强。'],
     ['为什么 40% 不修：根节点有一段分数修正是每个根着法搜完之后才加的，'
      '却被当成了下一轮剪枝的边界，需要重构成统一口径——已定位，没做完。'], False),

    (16, '分隔：结论与分工', None,
     ['最后收一下。'], None, False),

    (17, '结论、分工与下一步',
     ['分工那一句必须换成真实姓名，不要念占位词。'],
     ['三条。',
      '一，我们做的不是只能跑的 demo，而是每一步都能被数字裁决的系统。',
      '二，最大的收获是一个判断：瓶颈在数据和目标表示，不在网络也不在算力。',
      '三，分工四个人按层分：某某规则与搜索、某某评估与残局、'
      '某某数据与棋谱、某某界面与验证。',
      '下一步：省下 40% 节点、用排局当回归集、改目标表示并对标参照引擎。'],
     None, False),
]

CLOSING = ('一句话：我们把“棋力”这个很虚的词，拆成了 nps、节点数、胜率、排局命中率，'
           '四个可以被测量的东西。谢谢。')

CUTS = [
    ('第 3 页', '五层的逐条展开可以省掉，只说“规则、搜索、评估、对弈、数据”五个词', 12),
    ('第 5 页', '“开局有棋谱开局库托底，前十二手不耗搜索”那半句', 8),
    ('第 11 页', '“而卷积训练慢 2.7 倍、推理慢 4.9 倍”', 8),
    ('第 17 页', '“下一步”那一句只留前半段', 10),
]

CUT_SECS = sum(c[2] for c in CUTS)


def build_timeline():
    """按字数反算每页起止时间（秒）。"""
    timeline = []
    t = 0.0
    for page, title, _act, must, _extra, _img in SECTIONS:
        n = sum(len(x) for x in must)
        dur = n / PACE * 60
        timeline.append((page, title, t, t + dur, n))
        t += dur
    n_close = len(CLOSING)
    dur = n_close / PACE * 60
    timeline.append((0, '收尾句', t, t + dur, n_close))
    return timeline, t + dur


def fmt(sec):
    return '%d:%02d' % (int(sec) // 60, int(sec) % 60)


def build():
    timeline, total = build_timeline()
    must_total = sum(x[4] for x in timeline)

    doc = Document()
    set_style_font(doc.styles['Normal'], size=10.5)
    doc.styles['Normal'].paragraph_format.line_spacing = 1.3
    doc.styles['Normal'].paragraph_format.space_after = Pt(3)
    for name, size in (('Title', 20), ('Heading 1', 15), ('Heading 2', 12.5),
                       ('Heading 3', 11)):
        try:
            set_style_font(doc.styles[name], size=size)
        except KeyError:
            pass

    sec = doc.sections[0]
    sec.left_margin = Cm(2.3)
    sec.right_margin = Cm(2.3)
    sec.top_margin = Cm(2.2)
    sec.bottom_margin = Cm(2.2)

    # 封面
    p = doc.add_paragraph('定盘星 CALIBER', style='Title')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph('中国象棋人机对弈引擎 · 五分钟讲解 · 逐字讲稿')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p.runs:
        set_run_font(r)
        r.font.size = Pt(13)
    p = doc.add_paragraph('博弈论小组')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p.runs:
        set_run_font(r)
        r.font.size = Pt(12)

    doc.add_paragraph()
    info = doc.add_table(rows=5, cols=2)
    info.style = 'Table Grid'
    rows = [
        ('对应幻灯片', 'slides/中国象棋AI_博弈论小组_5分钟.pptx（17 页）'),
        ('时间校准', '【必说】共 %d 字。按 %d 字/分（正常偏快）约 %s；'
                     '按 %d 字/分（稳一点）约 %s。删掉第四节 4 条再省 %d 秒。'
                     '上台前用手机计一次时，以实测为准。'
                     % (must_total, PACE, fmt(total), PACE_SLOW,
                        fmt(must_total / PACE_SLOW * 60), CUT_SECS)),
        ('页码来源', '本文的页号与计时由字数反算，与 PPT 17 页一一对应；'
                     '图页（7、8、10、11、12、13、14）只讲两句话。'),
        ('怎么用', '【必说】照读；【补充】平时不念，只在被追问时加码。'
                   '超时按第四节的顺序删。'),
        ('速查表', '文末附「问答准备」与「深度口径速查」，上台前扫一遍。'),
    ]
    for i, (k, v) in enumerate(rows):
        for j, txt in enumerate((k, v)):
            cell = info.cell(i, j)
            cell.text = ''
            run = cell.paragraphs[0].add_run(txt)
            set_run_font(run)
            run.font.size = Pt(9.5)
            if j == 0:
                run.font.bold = True
    info.columns[0].width = Cm(2.9)
    info.columns[1].width = Cm(13.7)

    # 一、纪律
    doc.add_page_break()
    doc.add_heading('一 · 开口前先记住六条', level=1)
    for i, (h, body) in enumerate(DISCIPLINE, 1):
        p = doc.add_paragraph()
        run = p.add_run('%d. %s：' % (i, h))
        set_run_font(run)
        run.font.bold = True
        run = p.add_run(body)
        set_run_font(run)

    # 二、时间轴总表
    doc.add_heading('二 · 时间轴总表', level=1)
    doc.add_paragraph('这是逐字全念版的时间轴。按第四节删掉 4 条后，整体前移约 %d 秒。'
                      '页数多，图页千万别停顿。' % CUT_SECS)
    tl = doc.add_table(rows=len(timeline) + 1, cols=4)
    tl.style = 'Table Grid'
    for j, h in enumerate(('页', '内容', '起止', '秒')):
        cell = tl.cell(0, j)
        cell.text = ''
        run = cell.paragraphs[0].add_run(h)
        set_run_font(run)
        run.font.bold = True
        run.font.size = Pt(9.5)
    for i, (page, title, t0, t1, n) in enumerate(timeline, 1):
        vals = ('—' if page == 0 else str(page), title,
                '%s–%s' % (fmt(t0), fmt(t1)), '%d' % round(t1 - t0))
        for j, txt in enumerate(vals):
            cell = tl.cell(i, j)
            cell.text = ''
            run = cell.paragraphs[0].add_run(txt)
            set_run_font(run)
            run.font.size = Pt(9)
            if page == 0:
                run.font.bold = True
    tl.columns[0].width = Cm(1.2)
    tl.columns[1].width = Cm(9.6)
    tl.columns[2].width = Cm(3.2)
    tl.columns[3].width = Cm(1.6)

    # 三、逐段讲稿
    doc.add_page_break()
    doc.add_heading('三 · 逐段讲稿', level=1)
    doc.add_paragraph('每页的【必说】是计时基准；【补充】只在被追问时加。')
    for (page, title, act, must, extra, is_img), (pg, _t, t0, t1, _n) in zip(
            SECTIONS, timeline):
        tag = '【图页】' if is_img else ''
        doc.add_heading('%s–%s ｜ 第 %d 页 %s%s'
                        % (fmt(t0), fmt(t1), page, tag, title), level=2)
        if act:
            for a in act:
                p = doc.add_paragraph()
                run = p.add_run('【动作】' + a)
                set_run_font(run)
                run.font.bold = True
                run.font.size = Pt(9.5)
        for idx, line in enumerate(must):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            if idx == 0:
                run = p.add_run('【必说】')
                set_run_font(run)
                run.font.bold = True
            run = p.add_run(line)
            set_run_font(run)
        if extra:
            for e in extra:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.5)
                run = p.add_run('【补充】' + e)
                set_run_font(run)
                run.font.size = Pt(9)

    doc.add_heading('收尾句（背下来）', level=3)
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.5)
    run = p.add_run(CLOSING)
    set_run_font(run)
    run.font.bold = True

    # 四、超时删减
    doc.add_heading('四 · 超时按这个顺序删', level=1)
    doc.add_paragraph('四条全删共省 %d 秒，正好从 %s 压到 %s。'
                      '顺序是从“最不影响逻辑”排到“最影响”，删够就停。'
                      % (CUT_SECS, fmt(total), fmt(total - CUT_SECS)))
    ct = doc.add_table(rows=len(CUTS) + 1, cols=3)
    ct.style = 'Table Grid'
    for j, h in enumerate(('位置', '跳过的内容', '省下')):
        cell = ct.cell(0, j)
        cell.text = ''
        run = cell.paragraphs[0].add_run(h)
        set_run_font(run)
        run.font.bold = True
        run.font.size = Pt(10)
    for i, (loc, what, s) in enumerate(CUTS, 1):
        for j, txt in enumerate((loc, what, '约 %d 秒' % s)):
            cell = ct.cell(i, j)
            cell.text = ''
            run = cell.paragraphs[0].add_run(txt)
            set_run_font(run)
            run.font.size = Pt(9.5)
            if j == 0:
                run.font.bold = True
    ct.columns[0].width = Cm(2.6)
    ct.columns[1].width = Cm(12.0)
    ct.columns[2].width = Cm(2.0)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT)

    print('已生成: %s' % OUT)
    print('【必说】共 %d 字 → 约 %s（%d 秒）' % (must_total, fmt(total), total))
    print('缓冲: %d 秒' % max(0, 300 - int(total)))
    print()
    print('时间轴（用于同步 PPT 备注）:')
    for page, title, t0, t1, n in timeline:
        print('  %-6s %s–%s  %2d 秒  %s'
              % ('收尾' if page == 0 else '第%d页' % page,
                 fmt(t0), fmt(t1), round(t1 - t0), title))


if __name__ == '__main__':
    build()
