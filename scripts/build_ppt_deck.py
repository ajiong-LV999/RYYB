# -*- coding: utf-8 -*-
r"""
极简学术/工程组会风 PPT 生成脚本（两篇论文精读：Leonhardt 2015 + Vrhel 2022）
================================================================================
设计原则（去 AI 感、干净耐看、像人工精心排版）：
  - 全程纯白底色，仅用 1 种深蓝主色 (#1B365D) + 中性灰 + 极克制强调红 (#B83B3B)
  - 零 Emoji、零彩色大卡片堆砌、零浮夸口号，留白充足，重点突出
  - 简洁三线表风格、素雅学术 Matplotlib 配图（无花哨气泡框与感叹号）
  - 共 10 页（约 8-10 分钟），每页内置自然口语化的演讲备注

输出文件：
  - D:\RYYB\论文分享_Leonhardt2015与Vrhel2022.pptx
  - D:\RYYB\论文分享_讲稿与QA备忘.md
"""

from __future__ import annotations

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSET_DIR = os.path.join(PROJECT_ROOT, "outputs", "ppt_assets_clean")
os.makedirs(ASSET_DIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ASSET_DIR, ".mplconfig"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# =============================================================================
# 极简配色：纯白底 + 深蓝主色 + 深灰正文 + 浅灰辅助 + 暗红点缀
# =============================================================================
WHITE = RGBColor(255, 255, 255)
PRIMARY = RGBColor(27, 54, 93)       # #1B365D 学术深蓝
TEXT_DARK = RGBColor(38, 38, 38)     # #262626 正文黑灰
TEXT_GRAY = RGBColor(102, 102, 102)  # #666666 次要文字
LINE_GRAY = RGBColor(217, 217, 217)  # #D9D9D9 细分割线
TINT_BG = RGBColor(246, 248, 250)    # #F6F8FA 极淡灰底（仅用于公式/表头）
ACCENT_RED = RGBColor(184, 59, 59)   # #B83B3B 关键数值强调

FONT_CN = "Microsoft YaHei"


# =============================================================================
# 1. 学术素雅风格配图（无气泡、无感叹号、纯白底）
# =============================================================================
def make_chart_leonhardt(path: str):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), dpi=220, facecolor="white")

    # 左图：Table 1 四种光源临界光谱比例
    ax = axes[0]
    sources = ["A32 钨丝灯 (3200K)", "L7-C LED (3200K)", "L7-C LED (5600K)", "D56 日光 (5600K)"]
    pcts = [19.23, 20.23, 28.28, 29.05]
    colors = ["#8fa8c8", "#8fa8c8", "#2b579a", "#1b365d"]

    y = np.arange(len(sources))
    bars = ax.barh(y, pcts, height=0.52, color=colors)
    for idx, bar in enumerate(bars):
        ax.text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2,
                f"{pcts[idx]:.2f}%", va="center", ha="left", fontsize=9, color="#262626")
    ax.set_yticks(y)
    ax.set_yticklabels(sources, fontsize=9)
    ax.set_xlim(0, 36)
    ax.set_xlabel("临界光谱占比 (SOCS 总库 53,128 条)", fontsize=9)
    ax.set_title("Table 1：不同光源下的临界光谱占比", fontsize=10, fontweight="bold", color="#1b365d")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 右图：Fig. 6 色相角分布趋势示意
    ax = axes[1]
    h = np.linspace(0, 360, 361)
    d56 = (
        0.019
        + 0.015 * np.exp(-0.5 * ((h - 208) / 28) ** 2)
        + 0.006 * np.exp(-0.5 * ((h - 25) / 30) ** 2)
        + 0.005 * np.exp(-0.5 * ((h - 335) / 25) ** 2)
        - 0.004 * np.exp(-0.5 * ((h - 115) / 30) ** 2)
    )
    a32 = (
        0.014
        + 0.017 * np.exp(-0.5 * ((h - 212) / 26) ** 2)
        + 0.015 * np.exp(-0.5 * ((h - 24) / 22) ** 2)
        + 0.007 * np.exp(-0.5 * ((h - 355) / 20) ** 2)
        - 0.003 * np.exp(-0.5 * ((h - 110) / 35) ** 2)
    )

    ax.axvspan(180, 240, color="#dbeafe", alpha=0.55, label="180°-240° 蓝绿高危区")
    ax.axvspan(0, 50, color="#fee2e2", alpha=0.45, label="0°-50° 钨丝灯红橙区")
    ax.plot(h, d56, color="#1b365d", lw=2.0, label="D56 日光 (趋势示意)")
    ax.plot(h, a32, color="#b83b3b", lw=1.9, ls="--", label="A32 钨丝灯 (趋势示意)")
    ax.axhline(0.011, color="#888888", ls=":", lw=1.0)

    ax.set_xlim(0, 360)
    ax.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax.set_xticklabels(["0°\n红", "60°\n黄", "120°\n绿", "180°\n青", "240°\n蓝", "300°\n紫", "360°\n红"], fontsize=8.3)
    ax.set_ylim(0.008, 0.042)
    ax.set_ylabel("临界色度差 Δu'v'", fontsize=9)
    ax.set_title("Fig. 6：临界误差随色相角分布规律", fontsize=10, fontweight="bold", color="#1b365d")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_chart_vrhel(path: str):
    fig, ax = plt.subplots(figsize=(8.8, 3.65), dpi=220, facecolor="white")

    datasets = ["DT 色卡\n(240)", "SG 色卡\n(140)", "Textiles\n(4,827)", "In situ 自然光谱\n(2,262 · 含暗样本)"]
    r_old = [0.993, 0.991, 0.988, 0.939]
    r_sqrt = [0.995, 0.995, 0.987, 0.941]
    r_new = [0.997, 0.995, 0.992, 0.978]

    x = np.arange(len(datasets))
    w = 0.24
    b1 = ax.bar(x - w, r_old, width=w, color="#cbd5e1", label="原始 Sharma FOM")
    b2 = ax.bar(x, r_sqrt, width=w, color="#7d9ec0", label="Sharma FOM + 开根号")
    b3 = ax.bar(x + w, r_new, width=w, color="#1b365d", label="信号相关噪声 FOM + 开根号 (本文)")

    for bars, is_new in [(b1, False), (b2, False), (b3, True)]:
        for i, bar in enumerate(bars):
            v = bar.get_height()
            col = "#b83b3b" if (i == 3 and not is_new) else ("#1b365d" if is_new else "#555555")
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.0018, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold" if (is_new or i == 3) else "normal", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=9.2)
    ax.set_ylim(0.92, 1.012)
    ax.set_ylabel("与含噪平均 ΔE 的相关系数 |r|", fontsize=9.2)
    ax.set_title("47 台真实相机在不同光谱库上的相关度对比 (Vrhel & Trussell, 2022)", fontsize=10.2, fontweight="bold", color="#1b365d")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower left", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_chart_ryyb_repro(path: str):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), dpi=220, facecolor="white", gridspec_kw={"width_ratios": [1.15, 1.0]})

    # 左图：5种典型光源临界配对数
    ax = axes[0]
    lights = ["D65", "A 钨丝灯", "LED-B1", "LED-RGB1", "LED-V1"]
    n_ip15 = [4, 8, 3, 3, 7]
    n_rggb = [44, 36, 34, 31, 40]
    n_ctrl = [44, 125, 79, 72, 87]
    n_p35 = [30, 85, 52, 39, 61]

    x = np.arange(len(lights))
    w = 0.20
    ax.bar(x - 1.5 * w, n_ip15, width=w, color="#cbd5e1", label="iPhone 15 PM (实测RGGB)")
    ax.bar(x - 0.5 * w, n_rggb, width=w, color="#6b8fb8", label="fig14_RGGB (基准)")
    ax.bar(x + 0.5 * w, n_ctrl, width=w, color="#b83b3b", label="Ctrl_RYYB (仅换G→Y)")
    ax.bar(x + 1.5 * w, n_p35, width=w, color="#d9822b", label="Ctrl_RYYB (假设+35%进光)")

    for i in range(len(lights)):
        ax.text(x[i] + 0.5 * w, n_ctrl[i] + 2.0, str(n_ctrl[i]), ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#b83b3b")
        ax.text(x[i] - 0.5 * w, n_rggb[i] + 2.0, str(n_rggb[i]), ha="center", va="bottom",
                fontsize=8.0, color="#475569")

    ax.set_xticks(x)
    ax.set_xticklabels(lights, fontsize=8.8)
    ax.set_ylim(0, 152)
    ax.set_ylabel("临界配对数 |Z| (214 条真实色卡)", fontsize=9)
    ax.set_title("不同光源下的临界配对数对比", fontsize=10, fontweight="bold", color="#1b365d")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.4, loc="upper right", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 右图：真实案例 patch83 vs patch101
    tr_path = os.path.join(PROJECT_ROOT, "dataset", "train190.csv")
    tr_raw = np.loadtxt(tr_path, delimiter=",", skiprows=1)
    wl = tr_raw[:, 0]
    mask = wl <= 730
    wl = wl[mask]
    r83 = tr_raw[mask, 83]
    r101 = tr_raw[mask, 101]

    ax = axes[1]
    ax.plot(wl, r83, color="#4b5563", lw=2.0, label="patch83 (橄榄黄绿)")
    ax.plot(wl, r101, color="#1b365d", lw=2.0, ls="--", label="patch101 (含红边深绿)")
    ax.axvspan(660, 730, color="#fee2e2", alpha=0.45, label="660-730 nm 红边波段")

    inset = ax.inset_axes([0.05, 0.68, 0.30, 0.22])
    inset.add_patch(Rectangle((0.0, 0.0), 0.5, 1.0, facecolor=(0.35, 0.38, 0.16), edgecolor="#333333", lw=0.8))
    inset.add_patch(Rectangle((0.5, 0.0), 0.5, 1.0, facecolor=(0.11, 0.38, 0.23), edgecolor="#333333", lw=0.8))
    inset.text(0.25, 0.5, "p83", ha="center", va="center", fontsize=7.2, color="white")
    inset.text(0.75, 0.5, "p101", ha="center", va="center", fontsize=7.2, color="white")
    inset.set_xlim(0, 1); inset.set_ylim(0, 1); inset.set_xticks([]); inset.set_yticks([])
    inset.set_title("Δu'v'=0.075 (68步)", fontsize=7.4, pad=2, color="#333333")

    ax.set_xlim(380, 730)
    ax.set_ylim(0, 0.70)
    ax.set_xlabel("波长 λ (nm)", fontsize=9)
    ax.set_ylabel("反射率 R(λ)", fontsize=9)
    ax.set_title("典型案例：p83 vs p101 (A光源)", fontsize=10, fontweight="bold", color="#1b365d")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.02, 0.61), frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 2. 极简排版工具函数
# =============================================================================
def set_white_bg(slide):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


def add_line(slide, left, top, width, height, color):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    return sh


def add_box(slide, left, top, width, height, fill_color, border_color=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if border_color:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(0.75)
    else:
        sh.line.fill.background()
    return sh


def add_text(slide, left, top, width, height, text, size=14, bold=False, color=TEXT_DARK,
             align=PP_ALIGN.LEFT, line_spacing=1.28):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    r.font.name = FONT_CN
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_list(slide, left, top, width, height, items, size=14, space_after=10, line_spacing=1.30):
    """items: list of (bold_prefix, normal_text)"""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    for idx, (prefix, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing

        r0 = p.add_run()
        r0.text = "•  "
        r0.font.name = FONT_CN
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = PRIMARY

        if prefix:
            r1 = p.add_run()
            r1.text = prefix
            r1.font.name = FONT_CN
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = TEXT_DARK

        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_CN
        r2.font.size = Pt(size)
        r2.font.color.rgb = TEXT_DARK
    return tb


def add_header(slide, title: str, section_hint: str, page: int, total: int):
    set_white_bg(slide)
    add_text(slide, 0.70, 0.38, 9.8, 0.52, title, size=22, bold=True, color=PRIMARY)
    add_text(slide, 10.2, 0.48, 2.43, 0.34, section_hint, size=10.5, color=TEXT_GRAY, align=PP_ALIGN.RIGHT)
    add_line(slide, 0.70, 0.98, 11.93, 0.018, PRIMARY)
    # 简洁页脚
    add_line(slide, 0.70, 7.04, 11.93, 0.008, LINE_GRAY)
    add_text(slide, 0.70, 7.10, 8.5, 0.28, "文献分享：Leonhardt (CIC 2015) · Vrhel & Trussell (JIST 2022)",
             size=9.5, color=TEXT_GRAY)
    add_text(slide, 11.6, 7.10, 1.03, 0.28, f"{page} / {total}", size=9.5, color=TEXT_GRAY, align=PP_ALIGN.RIGHT)


def set_cell_border_horizontal(cell, top_hex=None, bottom_hex=None, sz="6"):
    """三线表极简边框设置"""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("lnL", "lnR", "lnT", "lnB"):
        old = tcPr.find(f"{{http://schemas.openxmlformats.org/drawingml/2006/main}}{tag}")
        if old is not None:
            tcPr.remove(old)
    for tag, col_hex in [("lnL", None), ("lnR", None), ("lnT", top_hex), ("lnB", bottom_hex)]:
        ln = OxmlElement(f"a:{tag}")
        if col_hex is None:
            noFill = OxmlElement("a:noFill")
            ln.append(noFill)
        else:
            ln.set("w", str(int(sz) * 1270))
            solidFill = OxmlElement("a:solidFill")
            srgbClr = OxmlElement("a:srgbClr")
            srgbClr.set("val", col_hex)
            solidFill.append(srgbClr)
            ln.append(solidFill)
        tcPr.append(ln)


def style_cell(cell, text, size=12, bold=False, color=TEXT_DARK, bg=None, align=PP_ALIGN.LEFT,
               top_hex=None, bottom_hex=None, sz="6"):
    if bg is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
    else:
        cell.fill.background()
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.10)
    cell.margin_right = Inches(0.10)
    cell.margin_top = Inches(0.06)
    cell.margin_bottom = Inches(0.06)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.18
    r = p.add_run()
    r.text = text
    r.font.name = FONT_CN
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    set_cell_border_horizontal(cell, top_hex=top_hex, bottom_hex=bottom_hex, sz=sz)


# =============================================================================
# 3. 生成 10 页极简人工风 PPT + 口语化讲稿
# =============================================================================
def build_clean_ppt():
    img_leon = os.path.join(ASSET_DIR, "clean_leonhardt2015.png")
    img_vrhel = os.path.join(ASSET_DIR, "clean_vrhel2022.png")
    img_ryyb = os.path.join(ASSET_DIR, "clean_ryyb_repro.png")

    make_chart_leonhardt(img_leon)
    make_chart_vrhel(img_vrhel)
    make_chart_ryyb_repro(img_ryyb)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 10
    notes_list = []

    def add_note(slide, pno, ptitle, dur, text):
        slide.notes_slide.notes_text_frame.text = f"【约 {dur}】\n\n{text.strip()}"
        notes_list.append((pno, ptitle, dur, text.strip()))

    # -------------------------------------------------------------------------
    # Slide 1: 封面（极简白底）
    # -------------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_white_bg(s1)
    add_line(s1, 0.90, 2.05, 0.08, 2.75, PRIMARY)
    add_text(s1, 1.25, 2.05, 10.8, 0.85, "相机色彩评估两篇论文分享", size=36, bold=True, color=PRIMARY)
    add_text(s1, 1.25, 3.00, 10.8, 0.45,
             "Leonhardt & Brendel (CIC 2015)  ·  Vrhel & Trussell (JIST 2022)",
             size=16, color=TEXT_DARK)
    add_text(s1, 1.25, 3.58, 10.5, 0.42,
             "从“临界光谱查死穴”与“信号相关 FOM 打分”看 RYYB 与 RGGB 的色彩评估",
             size=14, color=TEXT_GRAY)

    add_line(s1, 1.25, 4.95, 4.2, 0.015, LINE_GRAY)
    add_text(s1, 1.25, 5.15, 8.0, 0.70,
             "汇报人：________\n日  期：2026年12月",
             size=13, color=TEXT_GRAY, line_spacing=1.55)

    add_note(s1, 1, "封面", "20 秒",
        "大家好，今天分享两篇关于相机色彩评估的论文，一篇是 2015 年 ARRI 做的电影机临界光谱分析，另一篇是 2022 年 Vrhel 和 Trussell 关于测色相机品质因数 FOM 的文章。后面也会顺带汇报一下我把第一篇的方法套到 RYYB 数据上试跑的初步结果。")

    # -------------------------------------------------------------------------
    # Slide 2: 背景与目录
    # -------------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "分享背景与目录", "背景", 2, TOTAL)

    add_text(s2, 0.70, 1.35, 11.9, 0.42, "为什么要读这两篇？", size=16, bold=True, color=PRIMARY)
    add_text(s2, 0.70, 1.82, 11.8, 0.75,
             "在对比 RYYB 与 RGGB 传感器时，常见做法是用 24 色卡算无噪平均色差 ΔE。但只看无噪平均分存在两个盲区：一是掩盖了少数“算法怎么调都分不清”的极端颜色，二是忽略了实际拍照时亮部和暗部噪声分布不同。这两篇论文刚好分别补上这两块。",
             size=14, color=TEXT_DARK, line_spacing=1.38)

    add_line(s2, 0.70, 2.85, 11.93, 0.012, LINE_GRAY)
    add_text(s2, 0.70, 3.08, 11.9, 0.40, "今天主要讲三部分", size=16, bold=True, color=PRIMARY)

    toc = [
        ("一、Leonhardt & Brendel (CIC 2015)：", "如何从真实物体光谱库中，找出“相机分不清但人眼分得清”的临界颜色（排查硬件最差情况）。"),
        ("二、Vrhel & Trussell (JIST 2022)：", "如何用一个解析品质因数 FOM 快速预测真实含噪平均 ΔE，并解决老公式在暗部算歪的问题。"),
        ("三、结合 RYYB 课题的初步复现：", "用公开光谱数据试跑 Leonhardt (2015) 方法，对比 RGGB 与 RYYB 在不同光源下的混淆差异。"),
    ]
    add_list(s2, 0.80, 3.65, 11.6, 2.80, toc, size=14.5, space_after=18, line_spacing=1.35)

    add_note(s2, 2, "分享背景与目录", "45 秒",
        "先简单交代一下为什么选这两篇。我们最近在做 RYYB 和 RGGB 的对比，光看 24 色卡的无噪平均色差其实不太够：一来平均分容易把个别偏色很严重的颜色平均掉，二来真实相机有噪声，而且亮处暗处噪声不一样。今天分享的两篇正好一头一尾：2015 年这篇负责查“硬件最差死穴”，2022 年这篇负责“快速算准含噪整体分”，最后第三部分是我用现有数据试跑的一个小复现。")

    # -------------------------------------------------------------------------
    # Slide 3: Leonhardt (2015) 问题与方法
    # -------------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "一、Leonhardt (2015)：临界光谱的定义与筛选方法", "CIC 2015 · ARRI", 3, TOTAL)

    add_text(s3, 0.70, 1.22, 11.9, 0.36,
             "论文：Critical spectra in the color reproduction process of digital motion picture cameras (Leonhardt & Brendel, ARRI)",
             size=11, color=TEXT_GRAY)

    # 左栏：问题与思路
    add_text(s3, 0.70, 1.72, 5.5, 0.38, "1. 研究背景与核心思路", size=15.5, bold=True, color=PRIMARY)
    add_list(s3, 0.70, 2.20, 5.55, 4.40, [
        ("核心问题（设备同色异谱）：", "绝大多数相机不满足 Luther-Ives 条件。当两个不同光谱在相机中产生几乎相同的 RGB 输出时，后端无论用 3×3 矩阵还是复杂非线性算法，都不可能同时还原准确。"),
        ("以往做法的不足：", "过去常靠蒙特卡洛人造同色异谱光谱，但这些光谱在现实中未必存在。"),
        ("本文思路：", "直接采用 53,128 条真实物体实测光谱（SOCS 库）+ 实测 5 台 ARRI ALEXA 灵敏度，两两比对，筛选真实场景中“相机分不清、人眼一眼能分清”的临界光谱对。"),
    ], size=13.5, space_after=14, line_spacing=1.32)

    # 右栏：4个公式（简洁灰底公式块）
    add_text(s3, 6.65, 1.72, 5.9, 0.38, "2. 筛选流程（4 个核心公式）", size=15.5, bold=True, color=PRIMARY)

    eqs = [
        ("步骤 1 · 相机色度（剥离明暗）",
         "r = R / (R+G+B),    g = G / (R+G+B)",
         "同一物体在明暗处比例不变，先除掉亮度只比较色度。"),
        ("步骤 2 · 相机近同色异谱表 F",
         "‖ c(Q_T^T x_1) − c(Q_T^T x_2) ‖  ≤  φ_C = 0.005",
         "φ_C=0.005 对应 ALEXA 在 EI 400–800 的实测噪声晃动；小于此值视为相机分不清。"),
        ("步骤 3 · 人眼可分辨表 G",
         "‖ h(P_T^T x_1) − h(P_T^T x_2) ‖  ≥  φ_H = 0.011",
         "在 CIE 1976 UCS (u', v') 空间计算；0.011 约等于 10 步麦克亚当椭圆（人眼明显可辨）。"),
        ("步骤 4 · 临界光谱对 Z",
         "Z  =  F  ∧  G",
         "同时满足“相机分不清”且“人眼差别大”，即为硬件不可校正的临界对。"),
    ]
    for idx, (t_str, f_str, d_str) in enumerate(eqs):
        ty = 2.20 + idx * 1.15
        add_box(s3, 6.65, ty, 5.98, 1.02, TINT_BG, border_color=LINE_GRAY)
        add_text(s3, 6.80, ty + 0.05, 5.7, 0.28, t_str, size=11.5, bold=True, color=PRIMARY)
        add_text(s3, 6.80, ty + 0.34, 5.7, 0.30, f_str, size=12, bold=True, color=TEXT_DARK)
        add_text(s3, 6.80, ty + 0.65, 5.7, 0.32, d_str, size=10.5, color=TEXT_GRAY)

    add_note(s3, 3, "Leonhardt 2015 方法", "1.5 分钟",
        "第一篇是 ARRI 2015 年的论文，思路非常直观。因为真实相机做不到完全贴合人眼曲线，总会有两个不一样的物体，拍进相机里 RGB 几乎一样。既然输入给算法的数字都一样了，后面换再复杂的 3D LUT 或者 AI 也不可能把同一个数字同时调成两个颜色。\n"
        "以前有人用数学瞎造同色异谱光谱，但现实里可能根本没这种物体。这篇的做法很实在：拿 5.3 万条真实物体光谱库 SOCS，配上实测的 ARRI ALEXA 灵敏度，做两张配对表——左边看相机：去掉明暗后，如果两个色块的距离比相机噪点 0.005 还小，就记为相机分不清；右边看人眼：在均匀色度图 u'v' 里如果差了 0.011 以上（大概 10 步麦克亚当，肉眼一眼能看出不一样），就记为人眼分得清。两张表取交集，剩下的全都是硬件层面的死穴。")

    # -------------------------------------------------------------------------
    # Slide 4: Leonhardt (2015) 实验结果
    # -------------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "一、Leonhardt (2015)：ARRI ALEXA 实验结果", "CIC 2015 · 结果", 4, TOTAL)

    s4.shapes.add_picture(img_leon, Inches(0.70), Inches(1.22), width=Inches(11.93))

    add_line(s4, 0.70, 5.18, 11.93, 0.010, LINE_GRAY)
    add_list(s4, 0.70, 5.30, 11.9, 1.65, [
        ("临界比例不容忽视：", "即使是顶级电影机，在 3200K 钨丝灯下仍有 19.2% 的真实光谱涉及临界配对，5600K 日光下升至 29.1%。"),
        ("高危材质与色相：", "人工染料（照片、颜料、印刷品）误差最大（Δu'v' 可达 0.04）；色相上 180°–240° 蓝绿全光源最差，钨丝灯下 0°–50° 红橙明显变差，60°–150° 黄绿最安全。"),
        ("LED 误差略小的解释：", "论文发现 LED 下不可校正差略小于参考光，原因并非 LED 对相机更友好，而是 LED 本身对人眼显色性更差，缩小了人眼感知的差异。"),
    ], size=12.5, space_after=6, line_spacing=1.22)

    add_note(s4, 4, "Leonhardt 2015 结果", "1.5 分钟",
        "看它跑出来的结果，其实挺让人意外的。左图是 ARRI ALEXA 在 4 种影视光源下的统计：3200K 钨丝灯下有 19% 左右的物体会碰到临界配对，5600K 日光下更是有 29%。\n"
        "按材质看，人工染料（照片、油漆、印刷品）最容易出问题，最大色度差能到 0.04，差不多 40 步麦克亚当；花卉在钨丝灯下比较危险。\n"
        "按色相看（右图），所有光源下头号重灾区都是 180 到 240 度的青蓝色/蓝绿色；钨丝灯下 0 到 50 度的红橙色也会凸起；最稳定的是 60 到 150 度的黄绿色。另外论文还提到一个小现象：LED 下不可校正误差看起来反而略小，作者解释说这是因为 LED 本身显色性差，人眼自己都没看出那么大区别。")

    # -------------------------------------------------------------------------
    # Slide 5: Vrhel & Trussell (2022) 问题与核心改进
    # -------------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "二、Vrhel & Trussell (2022)：为什么老 FOM 会在暗部失准？", "JIST 2022 · 方法", 5, TOTAL)

    add_text(s5, 0.70, 1.22, 11.9, 0.36,
             "论文：Evaluation of Figures of Merit for Colorimetric Cameras (Vrhel & Trussell, JIST / CIC 2022)",
             size=11, color=TEXT_GRAY)

    # 左栏：背景与两个改动
    add_text(s5, 0.70, 1.72, 5.4, 0.38, "1. 背景与现有指标的问题", size=15.5, bold=True, color=PRIMARY)
    add_list(s5, 0.70, 2.20, 5.45, 4.45, [
        ("为什么需要解析 FOM：", "每次给几千条光谱加 1,000 次随机噪声跑蒙特卡洛仿真算平均 ΔE 太慢，需要一个快速解析公式来评估灵敏度好坏。"),
        ("Vora 值的局限：", "只衡量无噪子空间匹配度，与实际含噪 ΔE 相关性极差。"),
        ("经典 Sharma FOM 的漏洞：", "假设所有色块噪声方差相同。但真实散粒噪声随亮度变化（亮大暗小），而人眼在 CIELAB 中的敏感度正好相反（暗处极挑剔）。"),
        ("本文两项改进：", "① 改用逐样本信号相关噪声 K_n(r_i) 与各自雅可比权重配对相乘再平均；② 套用 1 − √(1 − FOM) 将平方误差拉回一次方线性关系。"),
    ], size=13, space_after=11, line_spacing=1.28)

    # 右栏：两色块算术直觉
    add_text(s5, 6.55, 1.72, 6.0, 0.38, "2. 直观例子：为什么全局等噪声假设会算大 50 倍？", size=15.5, bold=True, color=PRIMARY)

    tbl = s5.shapes.add_table(3, 4, Inches(6.55), Inches(2.25), Inches(6.08), Inches(1.65)).table
    h_cols = ["样本", "真实噪声 K", "人眼敏感权重 W", "真实危害 K×W"]
    for ci, ht in enumerate(h_cols):
        style_cell(tbl.cell(0, ci), ht, size=11, bold=True, color=PRIMARY, bg=TINT_BG, align=PP_ALIGN.CENTER,
                   top_hex="1B365D", bottom_hex="1B365D", sz="10")
    demo_rows = [
        ["亮白块", "100（光子多）", "1（亮处不敏感）", "100"],
        ["极暗块", "1（光子极少）", "1000（暗处极挑剔）", "1,000"],
    ]
    for ri, rv in enumerate(demo_rows, 1):
        b_hex = "1B365D" if ri == 2 else "D9D9D9"
        for ci, val in enumerate(rv):
            style_cell(tbl.cell(ri, ci), val, size=11.5, bold=(ci in (0, 3)), align=PP_ALIGN.CENTER,
                       bottom_hex=b_hex, sz="10" if ri == 2 else "4")

    add_box(s5, 6.55, 4.18, 6.08, 1.15, TINT_BG, border_color=LINE_GRAY)
    add_text(s5, 6.72, 4.28, 5.75, 0.30, "老公式（先各自平均，再相乘）：", size=12, bold=True, color=ACCENT_RED)
    add_text(s5, 6.72, 4.60, 5.75, 0.62,
             "平均噪声 50.5 × 平均权重 500.5 = 25,275（高估近 50 倍）\n相当于把亮块的大噪声错摊到了极敏感的暗块头上。",
             size=11.8, color=TEXT_DARK, line_spacing=1.25)

    add_box(s5, 6.55, 5.52, 6.08, 1.15, TINT_BG, border_color=PRIMARY)
    add_text(s5, 6.72, 5.62, 5.75, 0.30, "新公式（逐样本配对相乘，再平均）：", size=12, bold=True, color=PRIMARY)
    add_text(s5, 6.72, 5.94, 5.75, 0.62,
             "(100×1 + 1×1000) / 2 = 550（准确反映真实噪声危害）\n因此数据集中只要混入少量暗物体，新老公式就会拉开明显差距。",
             size=11.8, color=TEXT_DARK, line_spacing=1.25)

    add_note(s5, 5, "Vrhel 2022 核心思路", "2 分钟",
        "第二篇是 2022 年 Vrhel 和 Trussell 的工作。这篇公式看着很长，但核心意思用右边这个两个色块的例子一分钟就能讲明白。\n"
        "我们想用一个快公式（FOM）代替耗时上千次的噪声仿真。以前常用的 Sharma FOM 假设整张图里所有色块噪声一样大，但实际情况是：亮块光子多、散粒噪声大（比如 100），但人眼在亮处不太敏感（权重 1）；暗块光子少、散粒噪声小（比如 1），但人眼在暗处非常挑剔（权重 1000）。\n"
        "老公式相当于先求平均噪声 50.5、再求平均权重 500.5，一乘算出 25,000 多，把亮处的大噪声错算到暗处头上了，凭空放大了近 50 倍。Vrhel 2022 改成了每个样本拿自己的噪声乘自己的权重再求平均，算出准确的 550；另外把平方误差开个根号（1 减根号下 1 减 FOM），让分数和肉眼色差 ΔE 呈直线关系。")

    # -------------------------------------------------------------------------
    # Slide 6: Vrhel & Trussell (2022) 实验验证
    # -------------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "二、Vrhel & Trussell (2022)：47 台真机实测验证", "JIST 2022 · 结果", 6, TOTAL)

    s6.shapes.add_picture(img_vrhel, Inches(1.10), Inches(1.18), width=Inches(11.1))

    add_line(s6, 0.70, 5.18, 11.93, 0.010, LINE_GRAY)
    add_list(s6, 0.70, 5.30, 11.9, 1.65, [
        ("整体表现：", "在 47 台真实相机（RIT 28 台 + Tominaga 20 台手机剔除 1 离群机）× 4 套光谱库上，新 FOM 与 1,000 次含噪仿真 ΔE 的相关系数全部达到 0.978–0.997。"),
        ("暗样本对照实锤（Fig. 7）：", "In situ 含约 5% 极暗样本（L* < 15），导致老公式跌至 0.939；删去暗样本后老公式回升至 0.972，往纺织品库人为掺入 5% 暗样本则老公式立刻变差。"),
        ("落地提醒：", "论文默认纯散粒噪声模型；若用于评估手机极暗光下的 RYYB，需要在每通道噪声方差中补加读出噪声基底 σ_rn²。"),
    ], size=12.5, space_after=6, line_spacing=1.22)

    add_note(s6, 6, "Vrhel 2022 实验验证", "1 分钟",
        "看它在 47 台真实相机上的验证结果：Vora 值相关性太差这里没画；在普通色卡 DT、SG 上因为几乎没有很暗的色块，老公式还能做到 0.99 左右。但一到贴近真实环境的 In situ 自然光谱库，里面有 5% 亮度很低（L*<15）的暗样本，老公式相关度一下掉到 0.939，而新公式稳稳拉到了 0.978。作者还在 Fig. 7 做了正反对照：把暗样本删掉老公式就恢复，往纺织品里掺 5% 暗样本老公式就崩，完全印证了原因。最后顺带记一句：原文没加固定读出底噪，后面如果我们测极暗光 RYYB，把读出噪声项补进去就可以直接用。")

    # -------------------------------------------------------------------------
    # Slide 7: 两篇论文的对比与互补
    # -------------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "两篇论文的对比与互补关系", "小结对比", 7, TOTAL)

    tbl7 = s7.shapes.add_table(3, 5, Inches(0.70), Inches(1.45), Inches(11.93), Inches(3.85)).table
    widths7 = [2.05, 2.30, 2.55, 2.55, 2.48]
    for ci, wv in enumerate(widths7):
        tbl7.columns[ci].width = Inches(wv)

    h7 = ["论文", "关注维度", "核心方法", "主要价值", "局限与注意点"]
    for ci, ht in enumerate(h7):
        style_cell(tbl7.cell(0, ci), ht, size=12, bold=True, color=PRIMARY, bg=TINT_BG, align=PP_ALIGN.CENTER,
                   top_hex="1B365D", bottom_hex="1B365D", sz="10")

    r7 = [
        ("Leonhardt &\nBrendel\n(CIC 2015)",
         "最差情况 / 局部死穴\n（硬件辨色上限）",
         "真实光谱库两两配对\nZ = F(相机近) ∧ G(人眼远)",
         "剥离后端算法，直接定位哪些材质、色相、光源存在不可校正混淆。",
         "原论文固定半径 φ_C=0.005 仅适用于单台 RGB 相机，跨方案对比需归一化噪声尺度。"),
        ("Vrhel &\nTrussell\n(JIST 2022)",
         "整体均值 / 快速综合分\n（替代耗时仿真）",
         "逐样本信号相关噪声 FOM\n+ 开根号线性化",
         "毫秒级精准预测含噪平均 ΔE（|r| 达 0.978–0.997），修复暗部高估问题。",
         "仅反映平均色差，无法暴露局部同色异谱死穴；极暗光需补加读出噪声项。"),
    ]
    for ri, row_v in enumerate(r7, 1):
        b_hex = "1B365D" if ri == 2 else "D9D9D9"
        for ci, val in enumerate(row_v):
            style_cell(tbl7.cell(ri, ci), val, size=12, bold=(ci == 0),
                       color=PRIMARY if ci == 0 else TEXT_DARK,
                       align=PP_ALIGN.CENTER if ci == 0 else PP_ALIGN.LEFT,
                       bottom_hex=b_hex, sz="10" if ri == 2 else "4")

    add_box(s7, 0.70, 5.65, 11.93, 1.05, TINT_BG, border_color=LINE_GRAY)
    add_text(s7, 0.92, 5.78, 11.5, 0.80,
             "两篇的互补关系：评估 RYYB vs. RGGB 时，单看平均分可能掩盖特定色相偏色，单看临界配对又看不到整体信噪比变化。实际工作中建议两条线并行——用 Vrhel (2022) 思路评估各亮度档的综合含噪色准，用 Leonhardt (2015) 思路排查具体哪些灯光和颜色最容易混淆。",
             size=13, color=TEXT_DARK, line_spacing=1.32)

    add_note(s7, 7, "两篇对比与互补", "45 秒",
        "简单总结一下这两篇的关系，其实正好互补：2015 年这篇看的是“最差情况和局部死穴”，不管你后面用什么算法，先查硬件上有没有把两个颜色看成一个数；2022 年这篇看的是“整体含噪平均分”，让你不用跑几千次蒙特卡洛就能快速评估综合表现。所以我们在做 RYYB 对比时，两套工具合起来用会比较全面。")

    # -------------------------------------------------------------------------
    # Slide 8: 结合 RYYB 课题的初步尝试（方法改造与数据）
    # -------------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "三、结合 RYYB 的初步复现：方法改造与输入数据", "RYYB 尝试 · 设计", 8, TOTAL)

    # 左栏：复现时必须做的两个调整
    add_text(s8, 0.70, 1.35, 5.7, 0.40, "1. 照搬 Leonhardt (2015) 的两个坑与改造", size=15.5, bold=True, color=PRIMARY)
    add_list(s8, 0.70, 1.88, 5.75, 4.75, [
        ("问题一：坐标系压缩（不能用同一固定圆半径）",
         "\nRYYB 的黄通道覆盖绿+红，会把色度平面整体压扁且噪声呈斜椭圆。直接用 φ_C=0.005 会误把坐标缩放当成物理混淆。\n→ 改造：按各通道散粒与读出噪声算出 2×2 噪声协方差，改用马氏距离（95% 置信椭圆是否重叠）判定。"),
        ("问题二：原图 R/B 通道本身也有差异",
         "\n刊物图 14 估读的 RGGB 与 RYYB 曲线，其 R、B 通道也不完全相同。\n→ 改造：增设严格控制变量组 Ctrl_RYYB（固定 RGGB 的 R、B，仅把 G 换成 Y），剥离干扰。"),
    ], size=13.2, space_after=16, line_spacing=1.32)

    # 右栏：使用的公开数据清单
    add_text(s8, 6.80, 1.35, 5.8, 0.40, "2. 本次试跑使用的公开数据（380–730 nm）", size=15.5, bold=True, color=PRIMARY)
    tbl8 = s8.shapes.add_table(5, 2, Inches(6.80), Inches(1.88), Inches(5.83), Inches(3.35)).table
    tbl8.columns[0].width = Inches(1.85)
    tbl8.columns[1].width = Inches(3.98)
    style_cell(tbl8.cell(0, 0), "数据项", size=11.5, bold=True, color=PRIMARY, bg=TINT_BG, top_hex="1B365D", bottom_hex="1B365D", sz="10")
    style_cell(tbl8.cell(0, 1), "来源与说明", size=11.5, bold=True, color=PRIMARY, bg=TINT_BG, top_hex="1B365D", bottom_hex="1B365D", sz="10")
    d8 = [
        ("标准观察者", "CIE 1931 2° CMF（官方表）"),
        ("测试光源", "12 种 CIE 标准光源（D50/D65/A + 9 种典型 LED）"),
        ("物体色卡", "ACES 190 色 + ColorChecker 24 色 = 214 条（同步剔除 5 条 >1 曲线做 209 色复核）"),
        ("传感器 SSF", "刊物图 14 估读的 RGGB / RYYB，另取实测 iPhone 15 PM / Canon R5 / Mate 20 Pro 作真机参照"),
    ]
    for ri, (k, v) in enumerate(d8, 1):
        bh = "1B365D" if ri == 4 else "D9D9D9"
        style_cell(tbl8.cell(ri, 0), k, size=11.5, bold=True, bottom_hex=bh, sz="10" if ri == 4 else "4")
        style_cell(tbl8.cell(ri, 1), v, size=11.2, bottom_hex=bh, sz="10" if ri == 4 else "4")

    add_text(s8, 6.80, 5.45, 5.83, 1.10,
             "说明：刊物图 14 曲线为图像估读，不含绝对 QE 尺度，因此主实验在“等白板总电子数”下比较光谱形状与条件数，另设“假设 RYYB 多收光 +35%”情景做敏感性检查。",
             size=11.8, color=TEXT_GRAY, line_spacing=1.30)

    add_note(s8, 8, "RYYB 复现方法与数据", "1.5 分钟",
        "最后汇报一下我把 Leonhardt 2015 这套方法试着搬到我们手头数据上的结果。\n"
        "在动手时发现不能直接照搬原文的固定圆半径 0.005，因为 RYYB 的宽带黄通道会把色度坐标压扁，拿同一把尺子硬量会冤枉它；所以我改成了算每个样本的噪点椭圆，用马氏距离判断两个椭圆有没有撞在一起。另外为了严谨，我还建了一组控制变量 Ctrl_RYYB——把 R、B 锁死，只把 G 换成 Y。\n"
        "右边是这次用的数据，都是公开标准表加上刊物图 14 的估读曲线。这里要特别说明一下：因为图 14 没有绝对 QE 刻度，所以主实验先让两套方案白板总电子数一样，纯粹比滤光片形状；同时多跑了一组“假设 RYYB 多收 35% 光”的对照。")

    # -------------------------------------------------------------------------
    # Slide 9: 初步复现结果与局限
    # -------------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "三、初步复现结果：光源差异与典型混淆案例", "RYYB 尝试 · 结果", 9, TOTAL)

    s9.shapes.add_picture(img_ryyb, Inches(0.70), Inches(1.18), width=Inches(11.93))

    add_line(s9, 0.70, 5.20, 11.93, 0.010, LINE_GRAY)
    add_list(s9, 0.70, 5.32, 11.9, 1.65, [
        ("高危光源明显：", "A 钨丝灯与窄峰 LED（LED-RGB1/V1/B1）下，仅换 G→Y 临界配对数增加 2–3.5 倍；即便假设 RYYB 多收光 +35%，A 灯下仍有 85 对（RGGB 为 36 对）。"),
        ("典型翻车颜色：", "一是暖光下的深红/酒红与橙红；二是 660–730 nm 带陡峭“红边”的深绿与橄榄绿（右图 p83 vs p101，人眼差 68 步，黄通道长尾吃进红边导致重合）。"),
        ("对照无噪 CCM 的发现：", "A 光源下用 190 色拟合 3×3 CCM 测 24 色卡，无噪平均 ΔE00 两者接近（3.98 vs 4.18），说明只看无噪平均色差确实容易漏掉这类含噪混淆风险。"),
    ], size=12.4, space_after=5, line_spacing=1.20)

    add_note(s9, 9, "初步复现结果", "1.5 分钟",
        "看跑出来的结果，有三个比较有意思的观察：\n"
        "第一看左图，在 D65 日光下因为图 14 的 RGGB 绿曲线本身画得略宽，两者差距不大；但一切到 A 钨丝灯和窄峰 LED（像 LED-RGB1、LED-V1），仅把 G 换成 Y（红色柱子）临界配对就涨到 2 到 3.5 倍，哪怕给它额外加 35% 进光（橙色柱子），在钨丝灯下还是明显高于 RGGB。\n"
        "第二看右图，我们从 214 张真实色卡里挑出一个很直观的翻车例子：patch83 橄榄黄绿和 patch101 深翠绿，人眼差了 68 步。因为深翠绿在 660 到 730 纳米有一条陡峭的红边，RGGB 的绿通道早早截断不受影响，而图 14 的黄通道尾巴拖得比较长，把这条红边吸进去之后两个绿就撞在一起了。\n"
        "第三，我还顺手测了无噪 3×3 CCM 的 24 色平均 ΔE00，发现两者其实差不多（3.98 和 4.18），这也反过来印证了今天分享的主题——光看无噪均值确实查不出这种隐患。")

    # -------------------------------------------------------------------------
    # Slide 10: 总结与后续计划
    # -------------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "总结与后续计划", "总结", 10, TOTAL)

    add_text(s10, 0.70, 1.40, 11.5, 0.40, "本次阅读小结", size=16, bold=True, color=PRIMARY)
    add_list(s10, 0.70, 1.92, 11.6, 2.25, [
        ("Leonhardt (2015)：", "提供了不依赖后端算法的硬件辨色“查死穴”框架，用真实光谱库能直接锁定高危光源、材质与色相。"),
        ("Vrhel & Trussell (2022)：", "用逐样本信号相关噪声修正了经典 FOM 在暗部失准的问题，可作为后续快速评估整体含噪色准的基础公式。"),
        ("初步验证的边界：", "现有公开数据已跑通方法链路，但图 14 缺乏绝对 QE 与读出噪声，且 214 色样本量偏小，尚不能量化暗光下 RYYB 的进光收益拐点。"),
    ], size=14, space_after=12, line_spacing=1.32)

    add_line(s10, 0.70, 4.35, 11.93, 0.012, LINE_GRAY)
    add_text(s10, 0.70, 4.58, 11.5, 0.40, "下一步计划", size=16, bold=True, color=PRIMARY)
    add_list(s10, 0.70, 5.08, 11.6, 1.45, [
        ("补齐大光谱库：", "引入 Munsell 1600 / SOCS 等千条级真实光谱，画出完整的 0°–360° 色相分布对比。"),
        ("补齐实测模组参数：", "拿到真实 RGGB/RYYB 的绝对 SSF、满阱与读出噪声后，结合 Vrhel (2022) 含噪 FOM 量化亮光代价与暗光收益的平衡点。"),
    ], size=14, space_after=10, line_spacing=1.30)

    add_text(s10, 0.70, 6.45, 11.9, 0.42, "谢谢各位，欢迎指正和讨论。", size=15, bold=True, color=PRIMARY, align=PP_ALIGN.RIGHT)

    add_note(s10, 10, "总结与后续计划", "30 秒",
        "最后简单收个尾：这两篇论文一套负责查硬件死穴、一套负责快算含噪均值，正好能用在接下来的 RYYB 评测里。目前用公开数据已经把流程跑通了，下一步主要就是补大光谱库和真实模组的噪声标定参数，把亮暗光的权衡点算清楚。以上是我的分享，作为刚接触这一块的新手，有讲得不准确的地方欢迎大家指正！")

    # 保存新 PPT 与精简口语讲稿
    out_pptx = os.path.join(PROJECT_ROOT, "论文分享_Leonhardt2015与Vrhel2022.pptx")
    prs.save(out_pptx)

    md_lines = [
        "# 论文分享讲稿与 Q&A 备忘（Leonhardt 2015 + Vrhel 2022）",
        "",
        "- **配套 PPT**：[论文分享_Leonhardt2015与Vrhel2022.pptx](file:///D:/RYYB/论文分享_Leonhardt2015与Vrhel2022.pptx)（10 页，约 9–10 分钟，每页备注栏已写入同步讲稿）",
        "",
        "## 一、 逐页口播参考（自然讲就行，不用死背）",
        "",
    ]
    for pno, ptitle, dur, txt in notes_list:
        md_lines.append(f"### P{pno} · {ptitle}（约 {dur}）")
        for ln in txt.split("\n"):
            md_lines.append(f"> {ln}")
        md_lines.append("")

    md_lines += [
        "---",
        "",
        "## 二、 可能会被问到的 5 个问题",
        "",
        "1. **临界光谱对用 3D LUT 或 AI 能不能救回来？**",
        "   - 单像素颜色维度救不了，因为两个物体进相机后的带噪 RGB 已经落入同一个不确定区域，属于信息丢失；工程上要么改滤光片/IR-Cut，要么靠语义/空间上下文去猜（比如认出是树叶再往绿里拉）。",
        "2. **为什么 Leonhardt (2015) 非要用 SOCS 真实光谱库，不直接数学生成？**",
        "   - 数学上总能构造出无数同色异谱曲线，但很多在现实世界里根本不存在；用 5.3 万条真实物体测量值，筛出来的才是实际拍摄真正会遇到的风险材质。",
        "3. **Vrhel (2022) 为什么用 CIE76 ΔE 而不是 CIEDE2000 做验证？**",
        "   - 因为解析 FOM 里的雅可比矩阵是从 XYZ 到 CIELAB 的导数，天然对应 CIELAB 欧氏距离（CIE76），不包含 CIEDE2000 的色相/彩度非线性加权，用 CIE76 才能严格检验公式本身准不准。",
        "4. **第 9 页的复现是不是说明 RYYB 全面不如 RGGB？**",
        "   - 不是。这里测的是等总进光量（以及假设 +35% 进光）下的颜色分辨代价，且图 14 是估读曲线没有绝对 QE。RYYB 真正的收益在极暗光读出噪声主导区，这需要拿到实测 QE 和读出噪声后再量化。",
        "5. **第 9 页 `patch83 vs patch101` 的红边混淆怎么缓解？**",
        "   - 核心是黄通道在 650–700 nm 拖尾太长。收紧 IR-Cut 的长波截止边（如更陡地卡在 650 nm 附近）可以明显减轻红边串扰，代价是损失少量红光通光量。",
    ]
    out_md = os.path.join(PROJECT_ROOT, "论文分享_讲稿与QA备忘.md")
    with open(out_md, "w", encoding="utf-8") as fp:
        fp.write("\n".join(md_lines))

    print("生成完成:", out_pptx)
    print("讲稿完成:", out_md)


if __name__ == "__main__":
    build_clean_ppt()
