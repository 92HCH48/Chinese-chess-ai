# -*- coding: utf-8 -*-
"""生成五分钟讲稿的 Word 文档。

时间校准：中文演讲舒适语速约 260~280 字/分。
5 分钟 = 300 秒，扣掉缓冲，【必说】正文控制在 1,300 字上下。
"""

import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

OUT = r'D:\中国象棋_GPU版_难度梯度\slides\讲稿_中国象棋AI_5分钟.docx'
FONT = '微软雅黑'
PACE = 270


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
    ('演示时别让屏幕打脸',
     '想展示 8 层，就用「混合 / 大师」并载入中局或残局局面；'
     '不要拿「GPU混合」演示还声称 8 层，它开局因为 torch 开销只到 6 层。'),
]

SECTIONS = [
    dict(time='0:00–0:05', title='第 1 页 · 标题', secs=5,
         action=['站定，先不要点鼠标。'],
         must=['各位老师好，我们是博弈论小组，做的是定盘星——一个中国象棋人机对弈引擎。'],
         extra=None),

    dict(time='0:05–0:07', title='第 2 页 · 分隔：实现方案总览', secs=2,
         action=None,
         must=['先用四十秒讲清它怎么搭。'],
         extra=None),

    dict(time='0:07–0:47', title='第 3 页 · 零和博弈的五层解法（40 秒）', secs=40,
         action=None,
         must=[
             '先说定位。象棋是两人零和、完全信息博弈，标准解法就是极大极小搜索。'
             '但完整算不下去，分支太多，真正干活的是 α-β 剪枝。',
             '系统分五层。底下是规则层：着法生成、合法性、飞将、三次重复判和。'
             '往上是搜索层：负极大值、α-β、主要变例搜索、置换表、空着裁剪、后期着法削减。'
             '再往上是评估层：子力、位置价值表、机动性、将帅安全，还分开局中局残局分阶段。'
             '然后是对弈层：四种模式、三档难度，实时显示深度、节点、耗时。'
             '最上面是这轮才真正用起来的数据层：一千零九十五局棋谱，'
             '派生出开局库、策略网、排局测试集。',
             '五层串成一条主线：棋力靠深度，深度靠 nps。'
             '但后面你会看到，这条主线只解释了一半。',
         ],
         extra=['被问“为什么是极小极大”：象棋是零和完全信息，没有隐藏信息、没有随机性，'
                '所以不存在混合策略，最优策略就是确定性的极大极小解。'
                '这跟石头剪刀布那种需要混合策略的博弈是两类问题。',
                '被问各层细节：规则层还有 Zobrist 增量哈希、非法着法过滤；'
                '搜索层还有静态搜索、killer/history、迭代加深；'
                '评估层还有过河兵奖励（残局加权）、车占道、马活动度、入侵压力。']),

    dict(time='0:47–0:49', title='第 4 页 · 分隔：演示、实现与关键发现', secs=2,
         action=None,
         must=['下面直接看东西。'],
         extra=None),

    dict(time='0:49–1:25', title='第 5 页 · 演示：五个看点（36 秒）', secs=36,
         action=['双击 启动象棋.bat，等棋盘出来（约 2 秒）。',
                 '点“新局”，难度选「进阶」，模式选「纯搜索」，走一步，让 AI 回一手。',
                 '手指指向右下角那三个数。',
                 '最后点“残局学习”，载入“车兵胜单士”，让 AI 走三四步。'],
         must=[
             '界面四种模式、三个难度。入门档有个小心思：不是把搜索调浅，'
             '而是额外加 35% 的概率故意走软手——只有对手真会失误，初学者才有赢面，'
             '这是博弈设计，不是参数表。',
             '右边这三个数，深度、节点、耗时，是我们所有优化的落点。'
             '开局阶段有棋谱开局库托底，前十二手不消耗搜索时间。',
             '这个残局等下会用到，因为有一段时间，它在这里赢不下来。',
         ],
         extra=['演示前确认深度：要展示 8 层，用「混合 / 大师」+ 中局或残局局面；'
                '从开局演示就用「纯搜索 / 大师」，老实说“这个档位 5 层、1.9 秒出步”。']),

    dict(time='1:25–1:55', title='第 6 页 · 两处搜索提速（30 秒）', secs=30,
         action=None,
         must=[
             '只做两处加速，但每处都有裁决标准。',
             '第一处，王位增量缓存。搜索里最热的函数是攻击判断，每节点调用六次多，'
             '原来每次都要全盘扫九十格去找将。改成走子悔子时增量维护王位，这个开销就没了。',
             '第二处，把热路径上的字符串操作换成预计算表。',
             '第三条是规矩：语义等价的改动，节点数必须一个不差；改语义的，必须靠对局说话。',
         ],
         extra=['被问“为什么不用更激进的剪枝”：每加一个剪枝都要能证明它不改变搜索的'
                '数学结果。我们的判据就是节点数——等价改动节点数必须完全一致，'
                '这一条卡住了大部分“看起来更快”的改动。']),

    dict(time='1:55–2:25', title='第 7 页 · 验证：外部标准 + 内部 A/B（30 秒）', secs=30,
         action=None,
         must=[
             '这张表是所有结论的地基。',
             'perft 从开局逐层数合法着法，一到四层是 44、1920、79666、3290240，'
             '跟公认值逐位吻合——这是外部标准，不是我们自己算的。',
             '王位缓存快 1.26 倍而节点数完全不变；攻击判断单函数快 1.70 倍，'
             '12.4 万次穷举零差异。',
             '深度两个数分开说：上限 8 层，混合大师真能到 8 层——中局几秒、开局 66 秒；'
             '而 2500 毫秒的短预算下实际只到 5 层。',
             '最后，古谱排局一千零九十四题，正解首着 37.5%。',
         ],
         extra=['被追问排局口径：37.5% 是保守下界。同一题可能还有别的首着也能赢，会被判错；'
                '古谱里也混着少量“红先和”的题，引擎去赢当然赢不了。',
                '被追问深度：上限放开到 12 层时，中局实测能到 11 层。'
                '所以“深不深”不是瓶颈，单位时间能算多少节点才是。']),

    dict(time='2:25–2:52', title='第 8 页 · 发现一：网络对棋力贡献为零（27 秒）', secs=27,
         action=None,
         must=[
             '第一个发现反直觉：我们以为网络是亮点，一测不是。',
             '还是那套排局，四模式同台：纯搜索 37.5%，混合 37.5%，GPU 混合 36.7%，'
             '几乎一模一样；纯网络单独只有 10%，而随机是 2%。'
             '等时间对局里，纯网络对纯搜索是 0 胜 10 负。',
             '所以四个模式的差别，全在深度上限和时间预算上，不在网络本身。'
             '网络真正生效的地方只有开局库。',
         ],
         extra=['被问“那网络为什么留着”：一是它在开局库之外提供一点走法排序先验，'
                '虽然测不出显著收益；二是为了以后改目标表示，那才是唯一能突破天花板的路。',
                '不要说网络“没用”。准确说法是：在当前数据量和目标表示下，'
                '它对棋力的贡献在噪声范围内。',
                '这句很有分量，可以加：“我们用自己的数据，否掉了自己的卖点。”']),

    dict(time='2:52–3:22', title='第 9 页 · 发现二：架构不重要，数据管线才是杠杆（30 秒）',
         secs=30, action=None,
         must=[
             '为搞清网络差在哪，做了两组对照。',
             '第一组只修数据管线、一点架构都不换：同一个排局指标从 6.2% 涨到 20.9%，'
             '三点四倍。',
             '第二组换成本卷积网络，同数据同轮数：21.4%。只多半个百分点，'
             '一千零九十四题里差五道，是噪声；而卷积训练慢 2.7 倍、推理慢 4.9 倍。',
             '结论：杠杆在数据，不在结构。',
         ],
         extra=['为什么加参数也没用：现在 39 万参数配 5.3 万局面，是 7.4 倍过参数化'
                '（经验值大于 1 就开始过拟合）。',
                '更根本的是，90 路“目标格”本身有歧义上限——同一个格子可能有一到八种走法，'
                '模型结构上区分不了。所以下一步该改的是目标表示，'
                '比如 90 乘 90 的起终点编码，而不是换更大的网。']),

    dict(time='3:22–3:49', title='第 10 页 · 发现三：必胜的棋赢不下来（27 秒）', secs=27,
         action=None,
         must=[
             '第三个发现用户能直接感受到：必胜的棋，它赢不下来。',
             '车兵对士象全，理论上必胜，它走了一百手，没赢。'
             '我们用矩阵实验把两个嫌疑拆开：保持同样深度把网络关掉，二十四手就赢了，'
             '纯搜索五层也只用了三十手。',
             '根因是网络。它是用大师棋谱训的，几乎全是开局中局，残局里对“怎么赢”没有概念；'
             '但它的走法排序分会改变后期着法削减裁掉哪些着法，把真正的赢法裁掉了。',
             '修复两行：盘面简化到十四子以内，就关掉网络干预。一百手变成二十四手，'
             '而开局照旧用网络，着法不变。',
         ],
         extra=['说法要准：不是“网络错了”，是“它的先验来自错误的局面分布”。']),

    dict(time='3:49–4:09', title='第 11 页 · 三条负结果（20 秒）', secs=20,
         action=None,
         must=[
             '还有三件没做成的、一件不知道的。',
             '期望窗口，也就是 aspiration window，实测能省 40% 的节点，'
             '但根节点有个分数口径问题会把搜索带偏，已经回退、没用上。',
             '冷启动续训会毁模型，合法命中从 0.683 掉到 0.368，现在改成默认中止。',
             'GPU 其实没用上，torch 装的是 CPU 构建。'
             '最后一件不知道的：我们不知道自己绝对多强，因为没有外部对标。',
         ],
         extra=['被问“40% 为什么不修”：根节点有一段分数修正，是每个根着法搜完之后才加的，'
                '但它被当成了下一轮剪枝的边界。需要把根节点分数口径重构成统一的，'
                '已经定位、没做完。',
                '被问“GPU 装上会更强吗”：不会。这个网络只有两层、单次推理四十六微秒，'
                'GPU 对推理速度没有可测收益；而且网络对棋力的贡献本身在噪声范围内。']),

    dict(time='4:09–4:11', title='第 12 页 · 分隔：结论与分工', secs=2,
         action=None,
         must=['最后收一下。'],
         extra=None),

    dict(time='4:11–4:41', title='第 13 页 · 结论与分工（30 秒）', secs=30,
         action=['分工那一句必须换成真实姓名，不要念占位词。'],
         must=[
             '三条。',
             '一，我们做的不是一个只能跑的 demo，而是一个每一步都能被数字裁决的系统。'
             '棋力说不上强，但每个结论都有数。',
             '二，最大的收获不是棋力，是一个判断：瓶颈在数据和目标表示，'
             '不在网络结构，也不在算力。',
             '三，分工四个人按层分：某某规则与搜索，某某评估与残局，'
             '某某数据与棋谱，某某界面、验证与演示。',
             '下一步三件事：省下那 40% 的节点；评估补残局项并用排局当回归集，'
             '基线 37.5%；改目标表示，并与一个参照引擎打一场，把绝对位置量出来。',
         ],
         extra=None),
]

CLOSING = ('一句话：我们把“棋力”这个很虚的词，拆成了 nps、节点数、胜率、排局命中率，'
           '四个可以被测量的东西。谢谢。')

QA = [
    ('你们是 GPU 版吗？',
     'torch 装的是 CPU 构建，所以现在跑在 CPU 上。这个网络只有两层、单次推理四十六微秒，'
     'GPU 对推理没有可测收益；而棋力的瓶颈从来不是网络推理速度。'),
    ('你们深度到底几层？',
     '上限是 8 层。纯搜索档位锁在 5 层，所以你会看到两个数字。8 层是真的能到：'
     '中局几秒就到，开局要 66 秒一步——这也是为什么大师档的时间预算给到 120 秒。'
     '把上限放开到 12 层，中局实测能到 11 层。所以“深不深”不是我们的瓶颈，'
     '瓶颈是单位时间能算多少节点。'),
    ('排局 37.5% 算高还是低？',
     '没有绝对高低，看参照。它衡量的是首着能不能找到唯一的杀法正解，'
     '而古谱排局本来是给人类高手做的题，不是给机器做的。'
     '但它是外部标准，而且可复现——这就是它的价值。'),
    ('为什么不用 AlphaZero 那一套？',
     '因为它需要数量级更多的自对弈数据和一个可靠的价值网络。我们实测过：'
     '价值网络跟手工评估的相关性只有 0.36，当叶节点评估用反而让节点数涨了两到六成。'
     '数据量差两三个数量级，做了也是空中楼阁。'),
    ('网络到底有什么用？',
     '现在只在开局库之外提供一点走法排序的先验，测不出显著收益。'
     '它的价值是把训练链路跑通了；等目标表示改成 90×90 之后才有意义。'),
    ('你们组是博弈论，跟这些工程有什么关系？',
     '关系在三处。第一，问题是零和完全信息博弈，解是极大极小，α-β 只是它的剪枝加速。'
     '第二，难度梯度不是调参，是让对手真的会失误，这是博弈设计。'
     '第三，我们全程拿“能不能被证伪”当标准，跟博弈论里“策略要靠收益矩阵说话”'
     '是同一套思路。'),
]

# 压到五分钟用的删减顺序：(位置, 跳过的内容, 大约省下几秒)
CUTS = [
    ('第 5 页', '入门档那半句解释里，“只有对手真会失误，初学者才有赢面”可以不说',
     7),
    ('第 6 页', '整句跳过：“第二处，把热路径上的字符串操作换成预计算表。”', 6),
    ('第 12 页', '“继续说着”级别的过渡句可以并进上一句，省一次停顿', 4),
    ('第 9 页', '“而卷积训练慢 2.7 倍、推理慢 4.9 倍。”', 5),
    ('第 11 页', '整条跳过：“冷启动续训会毁模型……现在改成默认中止。”', 18),
    ('第 7 页', '“王位缓存快 1.26 倍而节点数完全不变；攻击判断单函数快 1.70 倍，'
               '12.4 万次穷举零差异。”压成一句“两条加速是 1.26 倍和 1.70 倍，节点数完全不变”', 11),
    ('第 13 页', '“下一步三件事”整段只说前半句（省 40% 节点 + 排局当回归集），'
                '后面“改目标表示、跟参照引擎打一场”留到问答', 18),
    ('第 3 页', '评估层与对弈层那两句压成一句：“再往上是评估层和对弈层，'
              '分阶段评估加四种模式三档难度。”', 13),
]

DEPTH_TABLE = [    ('模式 / 难度', '深度上限', '开局实测', '中局实测'),
    ('纯搜索 / 大师', '5', '5 层 / 1.9 秒', '5 层 / 0.5 秒'),
    ('混合 / 进阶', '6', '6 层 / 7.8 秒', '6 层 / 1.5 秒'),
    ('GPU混合 / 大师', '8', '6 层 / 20.3 秒', '8 层 / 7.9 秒'),
    ('混合 / 大师', '8', '8 层 / 66.3 秒', '8 层 / 5.8 秒'),
    ('上限放开到 12 层', '12', '8 层 / 120 秒', '11 层 / 120 秒'),
]


def build():
    doc = Document()
    set_style_font(doc.styles['Normal'], size=10.5)
    doc.styles['Normal'].paragraph_format.line_spacing = 1.35
    doc.styles['Normal'].paragraph_format.space_after = Pt(4)
    for name, size in (('Title', 20), ('Heading 1', 15), ('Heading 2', 12.5),
                       ('Heading 3', 11)):
        try:
            set_style_font(doc.styles[name], size=size)
        except KeyError:
            pass

    sec = doc.sections[0]
    sec.left_margin = Cm(2.4)
    sec.right_margin = Cm(2.4)
    sec.top_margin = Cm(2.2)
    sec.bottom_margin = Cm(2.2)

    must_chars = sum(len(x) for s in SECTIONS for x in s['must']) + len(CLOSING)

    p = doc.add_paragraph('定盘星 CALIBER', style='Title')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph('中国象棋人机对弈引擎 · 五分钟讲解 · 逐字讲稿')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p.runs:
        set_run_font(r)
        r.font.size = Pt(14)
    p = doc.add_paragraph('博弈论小组')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p.runs:
        set_run_font(r)
        r.font.size = Pt(12)

    doc.add_paragraph()
    info = doc.add_table(rows=4, cols=2)
    info.style = 'Table Grid'
    rows = [
        ('对应幻灯片', 'slides/中国象棋AI_博弈论小组_5分钟.pptx（共 13 页）'),
        ('时间校准', '全文【必说】%d 字，照读约 %d 分 %02d 秒（按 %d 字/分）。'
                     '按第三节的删减顺序跳过 8 处后约 5 分 00 秒。'
                     % (must_chars, int(must_chars / PACE),
                        int(must_chars / PACE * 60) % 60, PACE)),
        ('怎么用', '【必说】照读，它是计时基准；【补充】平时不念，只在提问时加码。'
                   '超时优先删第 11 页最后一条与第 13 页“下一步”最后两条。'),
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
    info.columns[0].width = Cm(3.0)
    info.columns[1].width = Cm(13.6)

    doc.add_page_break()
    doc.add_heading('一 · 开口前先记住五条', level=1)
    for i, (h, body) in enumerate(DISCIPLINE, 1):
        p = doc.add_paragraph()
        run = p.add_run('%d. %s：' % (i, h))
        set_run_font(run)
        run.font.bold = True
        run = p.add_run(body)
        set_run_font(run)

    doc.add_heading('二 · 逐段讲稿', level=1)
    doc.add_paragraph('每段的【必说】是计时基准；【补充】只在被追问时加。')
    for s in SECTIONS:
        doc.add_heading('%s　%s' % (s['time'], s['title']), level=2)
        if s['action']:
            for a in s['action']:
                p = doc.add_paragraph()
                run = p.add_run('【动作】' + a)
                set_run_font(run)
                run.font.bold = True
                run.font.size = Pt(9.5)
        for idx, line in enumerate(s['must']):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            if idx == 0:
                run = p.add_run('【必说】')
                set_run_font(run)
                run.font.bold = True
            run = p.add_run(line)
            set_run_font(run)
        if s['extra']:
            for e in s['extra']:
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

    # ---- 三、删减顺序 ----
    doc.add_page_break()
    doc.add_heading('三 · 压到五分钟的删减顺序', level=1)
    p = doc.add_paragraph()
    run = p.add_run(
        '重要：全文照读是 6 分 50 秒，不是 5 分钟。要正好 5 分钟，'
        '请按下面的顺序跳过这 8 处——顺序是从“最不影响逻辑”到“最影响”，'
        '删到第 5 条就够，第 6~8 条是保险。')
    set_run_font(run)
    run.font.bold = True

    ct = doc.add_table(rows=len(CUTS) + 1, cols=3)
    ct.style = 'Table Grid'
    for j, h in enumerate(('位置', '跳过的内容', '省下')):
        cell = ct.cell(0, j)
        cell.text = ''
        run = cell.paragraphs[0].add_run(h)
        set_run_font(run)
        run.font.bold = True
        run.font.size = Pt(10)
    for i, (loc, what, secs_saved) in enumerate(CUTS, 1):
        for j, txt in enumerate((loc, what, '约 %d 秒' % secs_saved)):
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

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    run = p.add_run('删完第 5 条后总时长约 5 分 05 秒；把收尾句念得慢一点，正好压在 5 分内。'
                    '宁可少讲一个数字，也不要把语速飙到 350 字/分——评委会听出来。')
    set_run_font(run)

    doc.add_page_break()
    doc.add_heading('附一 · 问答准备（不计入五分钟）', level=1)
    table = doc.add_table(rows=len(QA) + 1, cols=2)
    table.style = 'Table Grid'
    for j, h in enumerate(('可能被问', '怎么答')):
        cell = table.cell(0, j)
        cell.text = ''
        run = cell.paragraphs[0].add_run(h)
        set_run_font(run)
        run.font.bold = True
        run.font.size = Pt(10)
    for i, (q, a) in enumerate(QA, 1):
        for j, txt in enumerate((q, a)):
            cell = table.cell(i, j)
            cell.text = ''
            run = cell.paragraphs[0].add_run(txt)
            set_run_font(run)
            run.font.size = Pt(9.5)
            if j == 0:
                run.font.bold = True
    table.columns[0].width = Cm(4.4)
    table.columns[1].width = Cm(12.2)

    doc.add_heading('附二 · 深度口径速查', level=1)
    p = doc.add_paragraph()
    run = p.add_run('两个数字必须分开说：上限是 8 层；短预算下实际只到 5 层。')
    set_run_font(run)
    run.font.bold = True
    dt = doc.add_table(rows=len(DEPTH_TABLE), cols=4)
    dt.style = 'Table Grid'
    for i, row in enumerate(DEPTH_TABLE):
        for j, txt in enumerate(row):
            cell = dt.cell(i, j)
            cell.text = ''
            run = cell.paragraphs[0].add_run(txt)
            set_run_font(run)
            run.font.size = Pt(9.5)
            if i == 0:
                run.font.bold = True
    doc.add_paragraph(
        '注：开局实测指开局局面下的第一次搜索。GPU混合开局只到 6 层，'
        '是因为 torch 在 CPU 上推理把 20 秒预算吃掉了——演示时想展示 8 层，'
        '请用「混合 / 大师」并载入中局或残局局面。')

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT)
    print('已生成: %s' % OUT)
    print('【必说】正文字数: %d 字  →  约 %.2f 分钟 @ %d 字/分'
          % (must_chars, must_chars / PACE, PACE))


if __name__ == '__main__':
    build()
