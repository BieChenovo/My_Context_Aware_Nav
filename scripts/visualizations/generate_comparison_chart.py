import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

# ============================================================
# 中文字体：使用 FontProperties 直接指向 ttc 文件
# ============================================================
FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FONT_BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'

zh = FontProperties(fname=FONT_PATH)
zh_b = FontProperties(fname=FONT_BOLD)

plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 色彩
# ============================================================
C_BG        = '#FFFFFF'
C_TITLE     = '#1A1A2E'
C_HEAD_TRAD = '#E74C3C'
C_HEAD_OURS = '#27AE60'
C_PAIN_BG   = '#FFF5F5'
C_PAIN_BD   = '#FAD4D4'
C_TRAD_BG   = '#FBEEEE'
C_OURS_BG   = '#E8F8F0'
C_TRAD_TEXT = '#922B21'
C_OURS_TEXT = '#196F3D'
C_BORDER    = '#E0E0E0'

# ============================================================
# 数据
# ============================================================
rows = [
    {'pain': '误差累积',
     'trad': '感知→建图→定位→规划\n误差逐级传导放大',
     'ours': '信念图直接到动作\n消除误差链'},
    {'pain': '缺乏全局上下文',
     'trad': '规划器只看局部地图\n不知"哪里值得去"',
     'ours': '6层GAT多头注意力\n全图谱统一推理'},
    {'pain': '重规划代价高',
     'trad': '遇死胡同需重跑A*/D*\n计算开销大',
     'ours': '单次网络前向\n一步输出动作'},
    {'pain': '规则固定不鲁棒',
     'trad': '启发式函数一招鲜\n复杂地形性能下降',
     'ours': '海量场景训练\n自适应未知环境'},
]

# ============================================================
# 画布
# ============================================================
fig = plt.figure(figsize=(16, 9))
fig.patch.set_facecolor(C_BG)
ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis('off')

# ---- 标题 ----
ax.text(8, 8.4, '方案对比：传统串行流水线 vs 本文端到端策略',
        ha='center', fontsize=22, color=C_TITLE, fontproperties=zh_b)
ax.text(8, 7.95, 'Traditional Pipeline  vs  Context-Aware End-to-End Policy',
        ha='center', fontsize=11, color='#95A5A6', style='italic')

# ============================================================
# 表格布局
# ============================================================
TBL_LEFT, TBL_RIGHT = 0.6, 15.4
COL_W_PAIN = 3.4
COL_W_DESC = (TBL_RIGHT - TBL_LEFT - COL_W_PAIN) / 2

x_col1 = TBL_LEFT
x_col2 = TBL_LEFT + COL_W_PAIN
x_col3 = TBL_LEFT + COL_W_PAIN + COL_W_DESC

HDR_Y, HDR_H = 6.65, 0.75

def fill_cell(x, y, w, h, color, edge=C_BORDER, lw=0.8, alpha=1.0):
    box = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.02,rounding_size=0.08",
                          facecolor=color, edgecolor=edge, linewidth=lw, alpha=alpha)
    ax.add_patch(box)

# 表头
fill_cell(x_col1, HDR_Y, COL_W_PAIN, HDR_H, '#34495E', edge='#34495E')
ax.text(x_col1 + COL_W_PAIN/2, HDR_Y + HDR_H/2, '痛点',
        ha='center', va='center', fontsize=16, color='white', fontproperties=zh_b)

fill_cell(x_col2, HDR_Y, COL_W_DESC, HDR_H, C_HEAD_TRAD, edge=C_HEAD_TRAD)
ax.text(x_col2 + COL_W_DESC/2, HDR_Y + HDR_H/2, '传统串行方案',
        ha='center', va='center', fontsize=16, color='white', fontproperties=zh_b)

fill_cell(x_col3, HDR_Y, COL_W_DESC, HDR_H, C_HEAD_OURS, edge=C_HEAD_OURS)
ax.text(x_col3 + COL_W_DESC/2, HDR_Y + HDR_H/2, '本文方案',
        ha='center', va='center', fontsize=16, color='white', fontproperties=zh_b)

# ============================================================
# 数据行
# ============================================================
ROW_H = 1.25
ROW_GAP = 0.12
START_Y = HDR_Y - ROW_GAP - ROW_H

for i, row in enumerate(rows):
    y = START_Y - i * (ROW_H + ROW_GAP)

    # 痛点列
    fill_cell(x_col1, y, COL_W_PAIN, ROW_H, C_PAIN_BG, edge=C_PAIN_BD, lw=1.2)
    ax.text(x_col1 + 0.45, y + ROW_H/2, '✗',
            ha='center', va='center', fontsize=22, color=C_HEAD_TRAD, fontweight='bold')
    ax.text(x_col1 + 0.95, y + ROW_H/2, row['pain'],
            ha='left', va='center', fontsize=15, color=C_TRAD_TEXT, fontproperties=zh_b)

    # 传统列
    fill_cell(x_col2, y, COL_W_DESC, ROW_H, C_TRAD_BG, edge=C_PAIN_BD, lw=1.0)
    ax.text(x_col2 + COL_W_DESC/2, y + ROW_H/2, row['trad'],
            ha='center', va='center', fontsize=12.5, color=C_TRAD_TEXT,
            linespacing=1.5, fontproperties=zh)

    # 本方案列
    fill_cell(x_col3, y, COL_W_DESC, ROW_H, C_OURS_BG, edge='#A9DFBF', lw=1.0)
    ax.text(x_col3 + COL_W_DESC/2, y + ROW_H/2, row['ours'],
            ha='center', va='center', fontsize=12.5, color=C_OURS_TEXT,
            linespacing=1.5, fontproperties=zh_b)

# ============================================================
# 底部标语
# ============================================================
fill_cell(0.6, 0.25, 14.8, 0.85, '#EBF5FB', edge='#3498DB', lw=1.5, alpha=0.5)
ax.text(8, 0.67,
        '一句话总结：传统方案多模块串行、规则固化；本文方案端到端推理、自适应学习。',
        ha='center', va='center', fontsize=14, color='#2471A3', fontproperties=zh_b)

# ============================================================
# 保存
# ============================================================
save_path = os.path.join(PROJECT_ROOT, 'outputs', 'figures', 'method_comparison.png')
os.makedirs(os.path.dirname(save_path), exist_ok=True)
fig.savefig(save_path, dpi=180, bbox_inches='tight', facecolor=C_BG, edgecolor='none')
plt.close(fig)
print(f'已保存: {save_path}')
