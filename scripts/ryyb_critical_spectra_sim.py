# -*- coding: utf-8 -*-
"""
RYYB vs. RGGB 临界光谱（设备同色异谱）仿真验证脚本
================================================================
方法依据：
  Leonhardt & Brendel (CIC 2015):
  "Critical spectra in the color reproduction process of digital motion picture cameras"

核心改进（针对跨滤光片方案 RGGB vs. RYYB 的公平对比）：
  1. 规避“坐标系压缩陷阱”：原论文仅测单一 RGB 相机，故采用固定欧氏圆半径 phi_C=0.005。
     在对比 RGGB 与 RYYB 时，宽带 Y 通道会使 RYB 色度平面被显著压缩且噪声呈强各向异性；
     因此本脚本同时给出：
       (a) 原论文固定半径法（仅作对比，并演示为何不能直接跨方案评胜负）
       (b) 噪声协方差归一化马氏距离法（同一光照与曝光下的物理公平判据）
  2. 内置反例自检（RYYB-Linear: S_Y = S_G + 0.80*S_R）：
     在零噪声极限下与 RGGB 张成完全相同的 3D 光谱子空间，用于检验判据是否公平，
     并把 RYYB 的混淆增量拆分为“条件数放大（噪声脸盲）”与“滤光片形状偏移（子空间脸盲）”。
  3. 全流程模块化设计：后续拿到实测 SSF 与 Munsell/SOCS 光谱 CSV 后，
     只需替换 load_simulated_sensors() 与 generate_simulated_reflectances() 即可无缝切换。

注意：当前脚本全部传感器曲线与物体光谱均为【模拟/假设数据】，仅用于验证方法链路与物理趋势，
不代表任何量产模组的实测指标。
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "sim_leonhardt_ryyb")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(OUTPUT_DIR, ".mplconfig"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle


# =============================================================================
# 0. 全局配置与中文字体设置
# =============================================================================
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

WAVELENGTHS = np.arange(380.0, 785.0, 5.0)  # 380~780nm, 步长 5nm (81点，与 Leonhardt 2015 一致)
D_LAMBDA = 5.0


# =============================================================================
# 1. 标准色度学基础函数（CIE 1931 2° CMF、光源、u'v'、Lab/LCh、sRGB）
# =============================================================================
def _piecewise_gaussian(x: np.ndarray, mu: float, tau1: float, tau2: float) -> np.ndarray:
    t = np.where(x < mu, (x - mu) * tau1, (x - mu) * tau2)
    return np.exp(-0.5 * t * t)


def get_cie1931_cmf(wl: np.ndarray) -> np.ndarray:
    """
    CIE 1931 2° 标准观察者配色函数 (shape: [N_wl, 3])
    采用 Wyman, Sloan & Shirley (JCGT 2013) 多瓣分段高斯解析公式，精度约 0.001。
    """
    x_bar = (
        1.056 * _piecewise_gaussian(wl, 599.8, 0.0264, 0.0323)
        + 0.362 * _piecewise_gaussian(wl, 442.0, 0.0624, 0.0374)
        - 0.065 * _piecewise_gaussian(wl, 501.1, 0.0490, 0.0382)
    )
    y_bar = (
        0.821 * _piecewise_gaussian(wl, 568.8, 0.0213, 0.0247)
        + 0.286 * _piecewise_gaussian(wl, 530.9, 0.0613, 0.0322)
    )
    z_bar = (
        1.217 * _piecewise_gaussian(wl, 437.0, 0.0845, 0.0278)
        + 0.681 * _piecewise_gaussian(wl, 459.0, 0.0385, 0.0725)
    )
    return np.stack([x_bar, y_bar, z_bar], axis=-1)


def planck_spd(wl_nm: np.ndarray, cct_k: float) -> np.ndarray:
    """黑体辐射相对光谱功率分布"""
    wl_m = wl_nm * 1e-9
    c1 = 3.741771e-16
    c2 = 1.438777e-2
    spd = c1 / (wl_m**5 * (np.exp(c2 / (wl_m * cct_k)) - 1.0))
    return spd / np.max(spd)


def build_illuminants(wl: np.ndarray, cmf: np.ndarray) -> Dict[str, np.ndarray]:
    """
    构造 3 种典型光源（均按理想白板 CIE Y = 100 归一化，保证同等场景明视觉照度）：
      - D56 (5600K 模拟日光)
      - A32 (3200K 钨丝灯黑体辐射)
      - LED_5000K (典型蓝光芯片 + 黄色荧光粉窄峰白光 LED，480-495nm 存在明显青色谷底)
    """
    # 1) D56 模拟日光（5600K 黑体 + 轻度大气紫外/蓝端衰减与 Fraunhofer 轻微起伏）
    d56 = planck_spd(wl, 5600.0) * (1.0 / (1.0 + np.exp(-(wl - 395.0) / 14.0)))
    d56 *= 1.0 - 0.06 * np.exp(-0.5 * ((wl - 687.0) / 8.0) ** 2)

    # 2) A32 3200K 钨丝灯
    a32 = planck_spd(wl, 3200.0)

    # 3) 窄峰白光 LED (~5000K, 蓝光 450nm 尖峰 + 宽黄橙荧光粉 575nm + 485nm 青光凹谷)
    led_blue = 1.05 * np.exp(-0.5 * ((wl - 450.0) / 10.5) ** 2)
    led_phosphor = (
        0.72 * _piecewise_gaussian(wl, 568.0, 1.0 / 34.0, 1.0 / 56.0)
        + 0.28 * np.exp(-0.5 * ((wl - 615.0) / 28.0) ** 2)
    )
    led = led_blue + led_phosphor

    illuminants = {"D56 日光 (5600K)": d56, "A32 钨丝灯 (3200K)": a32, "白光 LED (窄峰~5000K)": led}
    # 统一归一化：使理想白板 R=1 对应的 CIE Y = 100
    for name, spd in illuminants.items():
        y_white = np.sum(spd * cmf[:, 1]) * D_LAMBDA
        illuminants[name] = spd * (100.0 / y_white)
    return illuminants


def xyz_to_uv_prime(xyz: np.ndarray) -> np.ndarray:
    """CIE XYZ -> CIE 1976 UCS (u', v')"""
    denom = np.maximum(xyz[..., 0] + 15.0 * xyz[..., 1] + 3.0 * xyz[..., 2], 1e-12)
    u_p = 4.0 * xyz[..., 0] / denom
    v_p = 9.0 * xyz[..., 1] / denom
    return np.stack([u_p, v_p], axis=-1)


def xyz_to_lab(xyz: np.ndarray, white_xyz: np.ndarray) -> np.ndarray:
    """CIE XYZ -> CIE L*a*b*（以当前光源白点为参考白）"""
    scaled = np.maximum(xyz / white_xyz[None, :], 0.0)
    delta = 6.0 / 29.0
    f = np.where(scaled > delta**3, np.cbrt(scaled), scaled / (3.0 * delta**2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_lch(lab: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CIE L*a*b* -> L*, C*, h_ab (度，范围 [0, 360))"""
    L = lab[..., 0]
    C = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    return L, C, h


def xyz_to_srgb_adapted(xyz: np.ndarray, src_white: np.ndarray) -> np.ndarray:
    """
    将任意光源下的 XYZ 通过 Bradford 色适应转换到 D65，再转为 sRGB (0~1)，
    用于可视化人眼适应后的色块（类似 Leonhardt Fig. 3）。
    """
    d65_white = np.array([95.047, 100.000, 108.883])
    M_bradford = np.array([
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ])
    M_inv = np.linalg.inv(M_bradford)
    cone_src = M_bradford @ src_white
    cone_dst = M_bradford @ d65_white
    M_adapt = M_inv @ np.diag(cone_dst / cone_src) @ M_bradford

    xyz_d65 = (xyz @ M_adapt.T) / 100.0
    M_xyz_to_srgb = np.array([
        [3.2406, -1.5372, -0.4986],
        [-0.9689, 1.8758, 0.0415],
        [0.0557, -0.2040, 1.0570],
    ])
    lin_rgb = np.clip(xyz_d65 @ M_xyz_to_srgb.T, 0.0, 1.0)
    srgb = np.where(lin_rgb <= 0.0031308, 12.92 * lin_rgb, 1.055 * (lin_rgb ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb, 0.0, 1.0)


# =============================================================================
# 2. 模拟传感器 SSF（RGGB vs. 真实感宽带 RYYB vs. 线性反例自检 RYYB-Linear）
# =============================================================================
@dataclass
class SensorModel:
    name: str
    short_name: str
    channel_names: Tuple[str, str, str]
    ssf: np.ndarray          # shape: [N_wl, 3], 顺序为 (R, G/Y, B)
    quad_mult: np.ndarray    # 2x2 像素阵列中各通道像素个数 [1, 2, 1]（G/Y 有两枚像素）
    read_noise_e: float = 2.5
    full_well_e: float = 18000.0


def load_simulated_sensors(wl: np.ndarray) -> Dict[str, SensorModel]:
    """
    构造对照实验的三套传感器（固定相同的 R、B 通道与 IR-Cut，仅替换中间通道）：
      1. RGGB: 经典窄/中带绿色滤光片 G
      2. RYYB (模拟宽带 Y): 典型黄色染料滤光片（蓝绿截止边略右移至 ~505nm，525~655nm 宽带平顶，
         非 G 与 R 的精确线性组合，在 D56 白板上 Y 通道进光量约为 G 的 1.42 倍）
      3. RYYB-Linear (反例自检): 精确线性组合 S_Y = S_G + 0.72 * S_R
         （用于验证：零噪声下绝不应增加临界光谱；有噪下仅体现条件数噪声放大）
    """
    # 公共硅光电二极管 QE 包络 + 660nm IR-Cut 红外截止片
    si_qe = 0.78 * np.exp(-0.5 * ((wl - 555.0) / 175.0) ** 2)
    ir_cut = 1.0 / (1.0 + np.exp((wl - 658.0) / 8.5))
    uv_cut = 1.0 / (1.0 + np.exp(-(wl - 400.0) / 7.0))
    base_opt = si_qe * ir_cut * uv_cut

    # 公共 B 与 R 通道滤光片透过率
    t_b = 0.82 * _piecewise_gaussian(wl, 456.0, 1.0 / 28.0, 1.0 / 34.0) + 0.025 * np.exp(-0.5 * ((wl - 535.0) / 35.0) ** 2)
    t_r = 0.86 * _piecewise_gaussian(wl, 610.0, 1.0 / 26.0, 1.0 / 48.0) + 0.03 * np.exp(-0.5 * ((wl - 525.0) / 30.0) ** 2)

    # RGGB 的 G 通道
    t_g = 0.84 * _piecewise_gaussian(wl, 535.0, 1.0 / 36.0, 1.0 / 44.0)

    # RYYB 的真实感宽带 Y 通道：
    #   - 短波上升沿在 ~506nm（比 G 的 ~490nm 偏右，模拟真实黄色颜料对蓝青光吸收更陡）
    #   - 宽带通带在 525~660nm 保持高透过率（~0.90），末端由公共 IR-Cut 截止
    #   - 在 560nm 附近带轻微染料凹槽/起伏，确保其并非 G 与 R 的精确线性组合
    y_rise = 1.0 / (1.0 + np.exp(-(wl - 506.0) / 9.5))
    y_ripple = 1.0 - 0.05 * np.exp(-0.5 * ((wl - 575.0) / 22.0) ** 2)
    t_y_real = 0.90 * y_rise * y_ripple

    ssf_r = base_opt * t_r
    ssf_g = base_opt * t_g
    ssf_b = base_opt * t_b
    ssf_y_real = base_opt * t_y_real

    # 反例自检曲线：与 RYYB-Real 具有相近的白板通光增益，但严格满足线性组合 S_Y = S_G + alpha * S_R
    alpha_lin = 0.72
    ssf_y_lin = ssf_g + alpha_lin * ssf_r

    quad = np.array([1.0, 2.0, 1.0])  # 2x2 阵元里 R:1, G/Y:2, B:1
    return {
        "RGGB": SensorModel("RGGB (基准)", "RGGB", ("R", "G", "B"), np.stack([ssf_r, ssf_g, ssf_b], axis=-1), quad),
        "RYYB": SensorModel("RYYB (模拟宽带Y)", "RYYB", ("R", "Y", "B"), np.stack([ssf_r, ssf_y_real, ssf_b], axis=-1), quad),
        "RYYB_LIN": SensorModel("RYYB-Linear (Y=G+0.72R自检)", "RYYB-Lin", ("R", "Y", "B"), np.stack([ssf_r, ssf_y_lin, ssf_b], axis=-1), quad),
    }


def compute_sensor_diagnostics(sensors: Dict[str, SensorModel], d56_spd: np.ndarray) -> List[str]:
    """输出第 2 周核心诊断指标：通道余弦相似度、条件数、D56 白板通光量比值"""
    lines = []
    white_g_ref = np.sum(d56_spd * sensors["RGGB"].ssf[:, 1]) * D_LAMBDA
    for key, s in sensors.items():
        r, m, b = s.ssf[:, 0], s.ssf[:, 1], s.ssf[:, 2]
        cos_rm = float(np.dot(r, m) / (np.linalg.norm(r) * np.linalg.norm(m)))
        cos_mb = float(np.dot(m, b) / (np.linalg.norm(m) * np.linalg.norm(b)))
        cos_rb = float(np.dot(r, b) / (np.linalg.norm(r) * np.linalg.norm(b)))

        # 单位范数归一化后的矩阵条件数（评估纯形状相关性）
        norm_mat = s.ssf / np.linalg.norm(s.ssf, axis=0, keepdims=True)
        cond_shape = float(np.linalg.cond(norm_mat))
        cond_raw = float(np.linalg.cond(s.ssf))

        white_resp = (d56_spd @ s.ssf) * D_LAMBDA
        mid_gain = white_resp[1] / white_g_ref
        total_gain = (white_resp[0] + 2 * white_resp[1] + white_resp[2]) / (
            np.sum(d56_spd * (sensors["RGGB"].ssf[:, 0] + 2 * sensors["RGGB"].ssf[:, 1] + sensors["RGGB"].ssf[:, 2])) * D_LAMBDA
        )
        lines.append(
            f"- **{s.name}**：cos(R,{s.channel_names[1]})={cos_rm:.4f}, cos({s.channel_names[1]},B)={cos_mb:.4f}, "
            f"cos(R,B)={cos_rb:.4f} | 形状条件数={cond_shape:.2f} (原始={cond_raw:.2f}) | "
            f"D56白板 {s.channel_names[1]}/G增益={mid_gain:.2f}x, 2×2像素总收光={total_gain:.2f}x"
        )
    return lines


# =============================================================================
# 3. 模拟真实感物体反射光谱数据库（2,000 条，覆盖 6 大类 SOCS 风格材质）
# =============================================================================
def generate_simulated_reflectances(wl: np.ndarray, seed: int = 2026) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成 2,000 条模拟物体光谱反射率 (shape: [N, N_wl]) 与类别标签：
      1. Smooth/Munsell (480条): 平滑宽带色片，覆盖全色相与明暗
      2. Paints/Dyes (520条): 人工颜料/印刷染料，含陡峭吸收边、双峰及长波副瓣（高同色异谱风险）
      3. Textiles (300条): 纺织染料，中宽带吸收 + 620~720nm 红外/深红尾翼变化
      4. Flowers (250条): 花卉色素（花青素/类胡萝卜素风格，红/橙/黄/紫陡峭阶跃）
      5. Leaves (220条): 植物叶片（叶绿素 450nm/670nm 吸收 + 550nm 绿峰 + 690nm 陡峭红边）
      6. Skin/Warm (230条): 肤色与暖灰（黑色素斜率 + 血红蛋白 540nm/577nm W型双吸收谷）
    """
    rng = np.random.default_rng(seed)
    spectra_list = []
    cat_list = []

    def clip_refl(r: np.ndarray) -> np.ndarray:
        return np.clip(r, 0.025, 0.96)

    # 1) Smooth / Munsell-like (480)
    for _ in range(480):
        mode = rng.choice(["bandpass", "bandstop", "step_up", "step_down"])
        base = rng.uniform(0.05, 0.35)
        amp = rng.uniform(0.25, 0.65)
        center = rng.uniform(420.0, 680.0)
        width = rng.uniform(35.0, 95.0)
        if mode == "bandpass":
            r = base + amp * np.exp(-0.5 * ((wl - center) / width) ** 2)
        elif mode == "bandstop":
            r = (base + amp) - amp * 0.85 * np.exp(-0.5 * ((wl - center) / width) ** 2)
        elif mode == "step_up":
            r = base + amp / (1.0 + np.exp(-(wl - center) / rng.uniform(14.0, 35.0)))
        else:
            r = base + amp / (1.0 + np.exp((wl - center) / rng.uniform(14.0, 35.0)))
        spectra_list.append(clip_refl(r))
        cat_list.append("平滑色片(Smooth)")

    # 2) Paints / Artificial Dyes / Printers (520) —— 多峰、陡边、易产生设备同色异谱
    for _ in range(520):
        base = rng.uniform(0.03, 0.18)
        r = np.full_like(wl, base)
        n_lobes = rng.choice([2, 3])
        for _l in range(n_lobes):
            c = rng.uniform(410.0, 710.0)
            w = rng.uniform(16.0, 48.0)
            a = rng.uniform(0.18, 0.68)
            r = r + a * np.exp(-0.5 * ((wl - c) / w) ** 2)
        # 随机加一个陡峭染料吸收谷
        if rng.random() < 0.65:
            notch_c = rng.uniform(460.0, 650.0)
            notch_w = rng.uniform(14.0, 32.0)
            r = r * (1.0 - rng.uniform(0.35, 0.82) * np.exp(-0.5 * ((wl - notch_c) / notch_w) ** 2))
        spectra_list.append(clip_refl(r))
        cat_list.append("人工颜料/印刷(Paints)")

    # 3) Textiles (300) —— 织物常见深红/近红外尾部抬升差异
    for _ in range(300):
        base = rng.uniform(0.04, 0.22)
        c1 = rng.uniform(430.0, 640.0)
        w1 = rng.uniform(22.0, 60.0)
        a1 = rng.uniform(0.20, 0.62)
        r = base + a1 * np.exp(-0.5 * ((wl - c1) / w1) ** 2)
        # 纺织合成染料典型 650~740nm 透射/反射抬升（造成肉眼接近但红/黄通道感知分歧）
        tail_edge = rng.uniform(625.0, 695.0)
        tail_amp = rng.uniform(0.05, 0.55)
        r = r + tail_amp / (1.0 + np.exp(-(wl - tail_edge) / rng.uniform(10.0, 24.0)))
        spectra_list.append(clip_refl(r))
        cat_list.append("纺织织物(Textiles)")

    # 4) Flowers (250) —— 鲜艳红、橙、黄、紫、粉的陡峭边沿光谱
    for _ in range(250):
        ftype = rng.choice(["red_orange", "yellow", "purple_pink"])
        base = rng.uniform(0.03, 0.12)
        if ftype == "red_orange":
            edge = rng.uniform(555.0, 625.0)
            r = base + rng.uniform(0.55, 0.82) / (1.0 + np.exp(-(wl - edge) / rng.uniform(7.0, 16.0)))
            # 部分花瓣带轻微 430nm 蓝反射偏品红
            r += rng.uniform(0.0, 0.22) * np.exp(-0.5 * ((wl - 430.0) / 24.0) ** 2)
        elif ftype == "yellow":
            edge = rng.uniform(495.0, 545.0)
            r = base + rng.uniform(0.60, 0.84) / (1.0 + np.exp(-(wl - edge) / rng.uniform(7.0, 15.0)))
            r *= 1.0 - rng.uniform(0.0, 0.20) * np.exp(-0.5 * ((wl - 650.0) / 35.0) ** 2)
        else:
            # 紫/洋红花：蓝峰 + 深红峰
            r = (
                base
                + rng.uniform(0.28, 0.65) * np.exp(-0.5 * ((wl - rng.uniform(425.0, 465.0)) / rng.uniform(22.0, 38.0)) ** 2)
                + rng.uniform(0.35, 0.78) / (1.0 + np.exp(-(wl - rng.uniform(610.0, 665.0)) / rng.uniform(9.0, 18.0)))
            )
        spectra_list.append(clip_refl(r))
        cat_list.append("花卉(Flowers)")

    # 5) Foliage / Leaves (220) —— 叶绿素绿峰 + 陡峭红边
    for _ in range(220):
        base = rng.uniform(0.03, 0.08)
        green_peak = rng.uniform(542.0, 565.0)
        green_amp = rng.uniform(0.10, 0.34)
        green_w = rng.uniform(22.0, 38.0)
        red_edge = rng.uniform(685.0, 715.0)
        red_amp = rng.uniform(0.35, 0.62)
        r = (
            base
            + green_amp * np.exp(-0.5 * ((wl - green_peak) / green_w) ** 2)
            + red_amp / (1.0 + np.exp(-(wl - red_edge) / rng.uniform(8.0, 15.0)))
        )
        # 少量秋叶/黄绿叶带 580~620nm 类胡萝卜素肩部
        if rng.random() < 0.35:
            r += rng.uniform(0.05, 0.22) * np.exp(-0.5 * ((wl - rng.uniform(580.0, 615.0)) / 25.0) ** 2)
        spectra_list.append(clip_refl(r))
        cat_list.append("植物叶片(Leaves)")

    # 6) Skin / Warm Neutrals (230) —— 黑色素吸收 + 血红蛋白 540/577nm 双吸收谷
    for _ in range(230):
        melanin = rng.uniform(0.15, 0.85)
        hb_strength = rng.uniform(0.08, 0.32)
        slope = 0.12 + 0.62 * (1.0 - melanin * 0.65) / (1.0 + np.exp(-(wl - rng.uniform(510.0, 565.0)) / rng.uniform(45.0, 75.0)))
        hb_dip = (
            1.0
            - hb_strength * np.exp(-0.5 * ((wl - 542.0) / 13.0) ** 2)
            - hb_strength * 0.92 * np.exp(-0.5 * ((wl - 577.0) / 12.0) ** 2)
        )
        r = slope * hb_dip + rng.uniform(-0.02, 0.04)
        spectra_list.append(clip_refl(r))
        cat_list.append("肤色/暖中性(Skin)")

    return np.array(spectra_list, dtype=np.float64), np.array(cat_list)


# =============================================================================
# 4. 临界光谱分析核心（同时支持固定圆法 & 噪声协方差马氏距离法）
# =============================================================================
@dataclass
class AnalysisResult:
    sensor_key: str
    illuminant_name: str
    white_g_electrons: float
    n_samples: int
    # 相机色度与噪声协方差
    cam_chrom: np.ndarray        # [N, 2]
    cam_cov: np.ndarray          # [N, 2, 2]
    # 人眼色度与色相
    uv_prime: np.ndarray         # [N, 2]
    hue_deg: np.ndarray          # [N]
    # 临界配对列表 (i < j)
    pair_i: np.ndarray
    pair_j: np.ndarray
    pair_duv: np.ndarray
    pair_dmahal: np.ndarray
    # 汇总指标
    n_critical_pairs: int
    n_critical_spectra: int
    pct_critical_spectra: float
    median_duv: float
    p95_duv: float


def compute_camera_signals_and_cov(
    reflectances: np.ndarray,
    spd: np.ndarray,
    sensor: SensorModel,
    exposure_scale: float,
    n_quads_avg: int = 16,
    apply_clip: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    计算每个样本在局部小色块（默认 4x4 个 2x2 阵元 = 8x8 像素平均，对应实际观测色块噪声，
    并在正常曝光下与 Leonhardt 2015 的平均色度不确定度 ~0.005 量级对齐）的电子数信号、
    相机色度 (c1, c2) 及其解析一阶噪声协方差 Sigma_c (2x2)。
    """
    # 单像素线性响应（每像素电子数）
    lighting_mat = spd[:, None] * sensor.ssf * D_LAMBDA  # [N_wl, 3]
    sig = (reflectances @ lighting_mat) * exposure_scale  # [N, 3]
    if apply_clip:
        sig = np.clip(sig, 1e-6, sensor.full_well_e)
    else:
        sig = np.maximum(sig, 1e-6)

    # n_quads_avg 个 2x2 阵元平均后的等效每通道均值方差:
    # Var(S_k) = (S_k + sigma_read^2) / (n_quads_avg * m_k)
    var_s = (sig + sensor.read_noise_e**2) / (n_quads_avg * sensor.quad_mult[None, :])  # [N, 3]

    # 相机色度 c = (S0/T, S1/T)
    T = np.sum(sig, axis=1)  # [N]
    c0 = sig[:, 0] / T
    c1 = sig[:, 1] / T
    chrom = np.stack([c0, c1], axis=-1)

    # 解析 2x3 雅可比矩阵 J = d(c0, c1) / d(S0, S1, S2)
    # J[0] = [(T - S0), -S0, -S0] / T^2
    # J[1] = [-S1, (T - S1), -S1] / T^2
    inv_T2 = 1.0 / (T * T)
    j00 = (T - sig[:, 0]) * inv_T2
    j01 = -sig[:, 0] * inv_T2
    j02 = j01

    j10 = -sig[:, 1] * inv_T2
    j11 = (T - sig[:, 1]) * inv_T2
    j12 = j10

    v0, v1, v2 = var_s[:, 0], var_s[:, 1], var_s[:, 2]
    cov00 = j00 * j00 * v0 + j01 * j01 * v1 + j02 * j02 * v2
    cov11 = j10 * j10 * v0 + j11 * j11 * v1 + j12 * j12 * v2
    cov01 = j00 * j10 * v0 + j01 * j11 * v1 + j02 * j12 * v2

    cov = np.empty((len(reflectances), 2, 2), dtype=np.float64)
    cov[:, 0, 0] = cov00
    cov[:, 1, 1] = cov11
    cov[:, 0, 1] = cov01
    cov[:, 1, 0] = cov01
    return sig, chrom, cov


def find_critical_pairs(
    reflectances: np.ndarray,
    spd: np.ndarray,
    cmf: np.ndarray,
    sensor: SensorModel,
    exposure_scale: float,
    white_g_electrons: float,
    illuminant_name: str,
    phi_h: float = 0.011,
    mode: str = "mahalanobis",
    tau_mahal: float = 2.448,     # sqrt(chi2_2(0.95)) ≈ 2.448 (95% 2D 置信椭圆)
    phi_c_fixed: float = 0.005,   # Leonhardt (2015) 原论文固定半径
    n_quads_avg: int = 16,
    apply_clip: bool = True,
    block_size: int = 250,
) -> AnalysisResult:
    """
    按分块向量化计算 N×N 配对矩阵，找出满足 Z = F ∧ G 的全部临界光谱对 (i < j)。
    """
    N = reflectances.shape[0]
    # 人眼 XYZ、白点、u'v'、Lab/LCh
    P_T = spd[:, None] * cmf * D_LAMBDA
    xyz = reflectances @ P_T
    white_xyz = np.sum(P_T, axis=0)
    uv = xyz_to_uv_prime(xyz)
    lab = xyz_to_lab(xyz, white_xyz)
    _, _, hue = lab_to_lch(lab)

    # 相机色度与噪声协方差
    _, chrom, cov = compute_camera_signals_and_cov(
        reflectances, spd, sensor, exposure_scale, n_quads_avg=n_quads_avg, apply_clip=apply_clip
    )

    pair_i_list, pair_j_list, pair_duv_list, pair_dm_list = [], [], [], []
    phi_h_sq = phi_h * phi_h
    tau_sq = tau_mahal * tau_mahal
    phi_c_sq = phi_c_fixed * phi_c_fixed

    for i0 in range(0, N, block_size):
        i1 = min(i0 + block_size, N)
        # 仅取上三角 j > i，所以 j 从 i0 开始即可
        uv_i = uv[i0:i1, None, :]       # [B, 1, 2]
        uv_j = uv[None, i0:, :]         # [1, M, 2]
        duv_sq = np.sum((uv_i - uv_j) ** 2, axis=-1)

        # 上三角掩码 (局部行 r 对应全局 i0+r，局部列 c 对应全局 i0+c)
        rows = np.arange(i0, i1)[:, None]
        cols = np.arange(i0, N)[None, :]
        mask_human = (cols > rows) & (duv_sq >= phi_h_sq)

        if not np.any(mask_human):
            continue

        # 相机色度差
        dc = chrom[i0:i1, None, :] - chrom[None, i0:, :]  # [B, M, 2]

        if mode == "fixed_euclidean":
            dc_sq = dc[..., 0] ** 2 + dc[..., 1] ** 2
            mask_crit = mask_human & (dc_sq <= phi_c_sq)
            if np.any(mask_crit):
                ri, cj = np.where(mask_crit)
                pair_i_list.append(ri + i0)
                pair_j_list.append(cj + i0)
                pair_duv_list.append(np.sqrt(duv_sq[ri, cj]))
                pair_dm_list.append(np.sqrt(dc_sq[ri, cj]))
        else:
            # 仅对满足人眼阈值 G 的候选对计算精确 2x2 马氏距离（极速！）
            ri, cj = np.where(mask_human)
            gi = ri + i0
            gj = cj + i0
            dx = chrom[gi, 0] - chrom[gj, 0]
            dy = chrom[gi, 1] - chrom[gj, 1]

            # S = Sigma_i + Sigma_j (对称正定 2x2)
            a = cov[gi, 0, 0] + cov[gj, 0, 0]
            d = cov[gi, 1, 1] + cov[gj, 1, 1]
            b = cov[gi, 0, 1] + cov[gj, 0, 1]
            det = np.maximum(a * d - b * b, 1e-24)
            dm_sq = (d * dx * dx - 2.0 * b * dx * dy + a * dy * dy) / det

            hit = dm_sq <= tau_sq
            if np.any(hit):
                pair_i_list.append(gi[hit])
                pair_j_list.append(gj[hit])
                pair_duv_list.append(np.sqrt(duv_sq[ri[hit], cj[hit]]))
                pair_dm_list.append(np.sqrt(dm_sq[hit]))

    if pair_i_list:
        pair_i = np.concatenate(pair_i_list)
        pair_j = np.concatenate(pair_j_list)
        pair_duv = np.concatenate(pair_duv_list)
        pair_dm = np.concatenate(pair_dm_list)
        involved = np.unique(np.concatenate([pair_i, pair_j]))
        n_crit_spec = int(len(involved))
        med_duv = float(np.median(pair_duv))
        p95_duv = float(np.percentile(pair_duv, 95))
    else:
        pair_i = np.array([], dtype=int)
        pair_j = np.array([], dtype=int)
        pair_duv = np.array([], dtype=float)
        pair_dm = np.array([], dtype=float)
        n_crit_spec = 0
        med_duv = 0.0
        p95_duv = 0.0

    return AnalysisResult(
        sensor_key=sensor.short_name,
        illuminant_name=illuminant_name,
        white_g_electrons=white_g_electrons,
        n_samples=N,
        cam_chrom=chrom,
        cam_cov=cov,
        uv_prime=uv,
        hue_deg=hue,
        pair_i=pair_i,
        pair_j=pair_j,
        pair_duv=pair_duv,
        pair_dmahal=pair_dm,
        n_critical_pairs=int(len(pair_i)),
        n_critical_spectra=n_crit_spec,
        pct_critical_spectra=100.0 * n_crit_spec / N,
        median_duv=med_duv,
        p95_duv=p95_duv,
    )


def compute_pair_mahalanobis(res: AnalysisResult, idx_i: np.ndarray, idx_j: np.ndarray) -> np.ndarray:
    """给定一组配对索引，计算它们在指定传感器结果中的马氏距离"""
    dx = res.cam_chrom[idx_i, 0] - res.cam_chrom[idx_j, 0]
    dy = res.cam_chrom[idx_i, 1] - res.cam_chrom[idx_j, 1]
    a = res.cam_cov[idx_i, 0, 0] + res.cam_cov[idx_j, 0, 0]
    d = res.cam_cov[idx_i, 1, 1] + res.cam_cov[idx_j, 1, 1]
    b = res.cam_cov[idx_i, 0, 1] + res.cam_cov[idx_j, 0, 1]
    det = np.maximum(a * d - b * b, 1e-24)
    return np.sqrt((d * dx * dx - 2.0 * b * dx * dy + a * dy * dy) / det)


# =============================================================================
# 5. 绘图函数（4 张核心诊断图）
# =============================================================================
def plot_fig1_ssf_and_illuminants(wl: np.ndarray, sensors: Dict[str, SensorModel], illuminants: Dict[str, np.ndarray], save_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    # 左图：传感器 SSF
    ax = axes[0]
    rggb = sensors["RGGB"].ssf
    ryyb = sensors["RYYB"].ssf
    ryyb_lin = sensors["RYYB_LIN"].ssf
    ax.plot(wl, rggb[:, 2], color="#2563eb", lw=2.2, label="公共 B 通道")
    ax.plot(wl, rggb[:, 0], color="#dc2626", lw=2.2, label="公共 R 通道")
    ax.plot(wl, rggb[:, 1], color="#16a34a", lw=2.5, label="RGGB: G 通道 (基准)")
    ax.plot(wl, ryyb[:, 1], color="#eab308", lw=2.8, label="RYYB: 宽带 Y 通道 (模拟)")
    ax.plot(wl, ryyb_lin[:, 1], color="#a16207", lw=1.6, ls="--", label="RYYB-Linear: G+0.72R (自检)")
    ax.fill_between(wl, rggb[:, 1], ryyb[:, 1], where=(ryyb[:, 1] > rggb[:, 1]), color="#fde047", alpha=0.22, label="Y 相对 G 的多收光波段")
    ax.set_title("模拟传感器光谱灵敏度曲线 (SSF)【假设曲线】", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("波长 λ (nm)")
    ax.set_ylabel("相对量子效率 / 灵敏度")
    ax.set_xlim(380, 740)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    # 右图：光源 SPD
    ax = axes[1]
    colors = ["#0284c7", "#ea580c", "#7c3aed"]
    for (name, spd), col in zip(illuminants.items(), colors):
        ax.plot(wl, spd / np.max(spd), lw=2.2, color=col, label=name)
    ax.set_title("测试光源相对光谱功率分布 (SPD)【模拟光源】", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("波长 λ (nm)")
    ax.set_ylabel("峰值归一化能量")
    ax.set_xlim(380, 760)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_hue_comparison(
    results_by_illum: Dict[str, Dict[str, AnalysisResult]],
    save_path: str,
):
    """
    复现并扩展 Leonhardt Fig. 6：
    左列：各色相角下的临界光谱对平均 Δu'v'（衡量翻车严重程度）
    右列：各色相角下的临界样品占比 %（衡量翻车频率，RGGB vs. RYYB 一目了然）
    """
    illum_names = list(results_by_illum.keys())
    fig, axes = plt.subplots(len(illum_names), 2, figsize=(13.5, 10.5), dpi=160, sharex=True)
    bins = np.linspace(0, 360, 37)  # 每 10° 一格
    centers = 0.5 * (bins[:-1] + bins[1:])

    # 色相分区参考底色提示
    hue_bands = [
        (0, 50, "#fee2e2", "红/橙"),
        (80, 150, "#dcfce7", "黄绿/绿"),
        (180, 240, "#cffafe", "青/蓝绿"),
        (270, 330, "#f3e8ff", "紫/洋红"),
    ]

    for row_idx, iname in enumerate(illum_names):
        res_rggb = results_by_illum[iname]["RGGB"]
        res_ryyb = results_by_illum[iname]["RYYB"]
        res_lin = results_by_illum[iname]["RYYB_LIN"]

        ax_duv = axes[row_idx, 0]
        ax_pct = axes[row_idx, 1]

        for x0, x1, bg, txt in hue_bands:
            ax_duv.axvspan(x0, x1, color=bg, alpha=0.45, zorder=0)
            ax_pct.axvspan(x0, x1, color=bg, alpha=0.45, zorder=0)
            if row_idx == 0:
                ax_duv.text(0.5 * (x0 + x1), 0.94, txt, transform=ax_duv.get_xaxis_transform(),
                            ha="center", va="top", fontsize=8, color="#475569")
                ax_pct.text(0.5 * (x0 + x1), 0.94, txt, transform=ax_pct.get_xaxis_transform(),
                            ha="center", va="top", fontsize=8, color="#475569")

        for res, color, ls, lw, lbl in [
            (res_rggb, "#16a34a", "-", 2.3, "RGGB (基准)"),
            (res_ryyb, "#d97706", "-", 2.5, "RYYB (模拟宽带Y)"),
            (res_lin, "#64748b", "--", 1.5, "RYYB-Linear (自检)"),
        ]:
            # 每个样品取其参与临界配对时的最大 Δu'v'（无配对则 NaN）
            max_duv_per_sample = np.full(res.n_samples, np.nan)
            if res.n_critical_pairs > 0:
                for idx_arr in (res.pair_i, res.pair_j):
                    for s_idx, d_val in zip(idx_arr, res.pair_duv):
                        if np.isnan(max_duv_per_sample[s_idx]) or d_val > max_duv_per_sample[s_idx]:
                            max_duv_per_sample[s_idx] = d_val

            bin_mean_duv = np.full(len(centers), np.nan)
            bin_crit_pct = np.zeros(len(centers))
            for b_idx in range(len(centers)):
                in_bin = (res.hue_deg >= bins[b_idx]) & (res.hue_deg < bins[b_idx + 1])
                cnt = np.sum(in_bin)
                if cnt > 0:
                    vals = max_duv_per_sample[in_bin]
                    valid = ~np.isnan(vals)
                    bin_crit_pct[b_idx] = 100.0 * np.sum(valid) / cnt
                    if np.any(valid):
                        bin_mean_duv[b_idx] = np.mean(vals[valid])

            ax_duv.plot(centers, bin_mean_duv, color=color, ls=ls, lw=lw, marker="o", ms=3.0, label=lbl)
            ax_pct.plot(centers, bin_crit_pct, color=color, ls=ls, lw=lw, marker="o", ms=3.0, label=lbl)

        ax_duv.axhline(0.011, color="#94a3b8", ls=":", lw=1.0, label="人眼阈值 φ_H=0.011" if row_idx == 0 else None)
        ax_duv.set_ylabel("临界平均最大 Δu'v'", fontsize=9.5)
        ax_duv.set_title(f"{iname}｜临界色差强度 (按色相角)", fontsize=10.5, fontweight="bold")
        ax_duv.set_ylim(0.008, 0.048)
        ax_duv.grid(True, alpha=0.25)

        ax_pct.set_ylabel("该色相临界样品占比 (%)", fontsize=9.5)
        ax_pct.set_title(f"{iname}｜临界混淆高发率 (按色相角)", fontsize=10.5, fontweight="bold")
        ax_pct.set_ylim(0, 100)
        ax_pct.grid(True, alpha=0.25)

        if row_idx == 0:
            ax_duv.legend(fontsize=8.2, loc="upper right", ncol=2)
            ax_pct.legend(fontsize=8.2, loc="upper right")

    for ax in axes[-1, :]:
        ax.set_xlabel("CIE LCh_ab 色相角 h (°)  [0°红 / 90°黄 / 150°绿 / 210°青 / 270°蓝 / 330°品红]", fontsize=9.5)
        ax.set_xticks(np.arange(0, 361, 60))
        ax.set_xlim(0, 360)

    fig.suptitle("RGGB vs. RYYB 色相环死穴对比（马氏距离噪声归一化，单像素白板 G=3000 e-, 4x4阵元色块）【模拟数据】", fontsize=12.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_category_and_exposure(
    res_d56_rggb: AnalysisResult,
    res_d56_ryyb: AnalysisResult,
    categories: np.ndarray,
    exposure_sweep_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_path: str,
):
    """
    左图：按 6 大物体材质分类对比临界样品占比（呼应 Leonhardt Fig. 5）
    右图：从极暗光到亮光的曝光扫描（检验暗光下 RYYB 进光优势能否反超/缩小差距）
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=160)

    # 左图：按材质类别
    ax = axes[0]
    unique_cats = [
        "人工颜料/印刷(Paints)",
        "花卉(Flowers)",
        "植物叶片(Leaves)",
        "纺织织物(Textiles)",
        "肤色/暖中性(Skin)",
        "平滑色片(Smooth)",
    ]
    rggb_hit = np.zeros(res_d56_rggb.n_samples, dtype=bool)
    if res_d56_rggb.n_critical_pairs > 0:
        rggb_hit[res_d56_rggb.pair_i] = True
        rggb_hit[res_d56_rggb.pair_j] = True

    ryyb_hit = np.zeros(res_d56_ryyb.n_samples, dtype=bool)
    if res_d56_ryyb.n_critical_pairs > 0:
        ryyb_hit[res_d56_ryyb.pair_i] = True
        ryyb_hit[res_d56_ryyb.pair_j] = True

    rggb_pcts, ryyb_pcts = [], []
    for c in unique_cats:
        m = categories == c
        rggb_pcts.append(100.0 * np.mean(rggb_hit[m]))
        ryyb_pcts.append(100.0 * np.mean(ryyb_hit[m]))

    x = np.arange(len(unique_cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, rggb_pcts, width=w, color="#16a34a", alpha=0.88, label="RGGB (基准)")
    b2 = ax.bar(x + w / 2, ryyb_pcts, width=w, color="#d97706", alpha=0.88, label="RYYB (模拟宽带Y)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels([c.split("(")[0] + "\n(" + c.split("(")[1] for c in unique_cats], fontsize=8.5)
    ax.set_ylabel("临界样品占比 (%)")
    ax.set_ylim(0, max(max(rggb_pcts), max(ryyb_pcts)) + 12)
    ax.set_title("D56 日光下不同物体材质的临界混淆占比", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=9)

    # 右图：曝光 / 亮度档扫描（暗光读出噪声区 -> 亮光散粒噪声区）
    ax = axes[1]
    styles = {
        "RGGB": ("#16a34a", "-", "o", "RGGB (基准)"),
        "RYYB": ("#d97706", "-", "s", "RYYB (模拟宽带Y)"),
        "RYYB_LIN": ("#64748b", "--", "^", "RYYB-Linear (Y=G+0.72R自检)"),
    }
    for key, (exps, pcts) in exposure_sweep_data.items():
        col, ls, mk, lbl = styles[key]
        ax.plot(exps, pcts, color=col, ls=ls, marker=mk, lw=2.2, ms=6, label=lbl)

    ax.set_xscale("log")
    ax.set_xlabel("场景亮度 / 曝光档（RGGB 单像素白板 G 通道电子数 e-，左暗右亮）")
    ax.set_ylabel("全库临界样品占比 (%)")
    ax.set_title("暗光到亮光全档位扫描（D56 日光，4x4阵元马氏距离判据）", fontsize=11, fontweight="bold")
    ax.axvspan(10, 120, color="#e2e8f0", alpha=0.5, label="极暗光（读出噪声主导区）")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_top_cases(
    wl: np.ndarray,
    reflectances: np.ndarray,
    categories: np.ndarray,
    spd: np.ndarray,
    cmf: np.ndarray,
    res_rggb: AnalysisResult,
    res_ryyb: AnalysisResult,
    top_cases: List[Tuple[int, int, float, float, float]],
    save_path: str,
):
    """
    展示 Top-4 “RYYB 严重混淆、但 RGGB 能清楚区分”的典型案例（复现 Leonhardt Fig. 3 & Fig. 4）：
      左：两条反射率曲线 + 人眼真实色块对比
      中：RGGB 相机色度平面与 95% 噪声椭圆（明显分离）
      右：RYYB 相机色度平面与 95% 噪声椭圆（严重重叠）
    """
    n_cases = len(top_cases)
    if n_cases == 0:
        return
    P_T = spd[:, None] * cmf * D_LAMBDA
    white_xyz = np.sum(P_T, axis=0)

    fig, axes = plt.subplots(n_cases, 3, figsize=(13.5, 3.3 * n_cases), dpi=160)
    if n_cases == 1:
        axes = axes[None, :]

    def draw_cov_ellipse(ax, mean, cov, n_std=2.448, **kwargs):
        vals, vecs = np.linalg.eigh(cov)
        vals = np.maximum(vals, 1e-18)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        theta = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        w_e, h_e = 2.0 * n_std * np.sqrt(vals)
        ell = Ellipse(xy=mean, width=w_e, height=h_e, angle=theta, **kwargs)
        ax.add_patch(ell)

    for row, (i, j, duv, dm_rggb, dm_ryyb) in enumerate(top_cases):
        srgb_i = xyz_to_srgb_adapted((reflectances[i:i+1] @ P_T), white_xyz)[0]
        srgb_j = xyz_to_srgb_adapted((reflectances[j:j+1] @ P_T), white_xyz)[0]

        # Col 0: 光谱反射率 + 人眼真实色块
        ax0 = axes[row, 0]
        ax0.plot(wl, reflectances[i], color="#1d4ed8", lw=2.2, label=f"样本#{i} ({categories[i].split('(')[0]})")
        ax0.plot(wl, reflectances[j], color="#dc2626", lw=2.2, ls="--", label=f"样本#{j} ({categories[j].split('(')[0]})")
        ax0.set_xlim(380, 740)
        ax0.set_ylim(0, 1.05)
        ax0.set_ylabel("反射率 R(λ)")
        if row == n_cases - 1:
            ax0.set_xlabel("波长 λ (nm)")
        ax0.grid(True, alpha=0.25)
        ax0.legend(fontsize=7.8, loc="upper left")
        ax0.set_title(f"案例 {row+1}｜人眼 Δu'v'={duv:.4f} (≈{duv/0.0011:.0f}步MacAdam)", fontsize=9.8, fontweight="bold")

        # 右上角嵌入两个真实 sRGB 色块对比
        inset = ax0.inset_axes([0.66, 0.08, 0.30, 0.28])
        inset.add_patch(Rectangle((0.0, 0.0), 0.5, 1.0, facecolor=srgb_i, edgecolor="#1e293b", lw=1.0))
        inset.add_patch(Rectangle((0.5, 0.0), 0.5, 1.0, facecolor=srgb_j, edgecolor="#1e293b", lw=1.0))
        inset.text(0.25, 0.5, f"#{i}", ha="center", va="center", fontsize=7.5,
                   color="white" if np.mean(srgb_i) < 0.45 else "black", fontweight="bold")
        inset.text(0.75, 0.5, f"#{j}", ha="center", va="center", fontsize=7.5,
                   color="white" if np.mean(srgb_j) < 0.45 else "black", fontweight="bold")
        inset.set_xlim(0, 1)
        inset.set_ylim(0, 1)
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_title("人眼真实色块", fontsize=7.5, pad=2)

        # Col 1 & Col 2: RGGB vs RYYB 色度与 95% 噪声椭圆
        for col_idx, (res, title_prefix, dm_val, xlabel, ylabel) in enumerate([
            (res_rggb, "RGGB 色度空间 (分得清)", dm_rggb, "r = R/(R+G+B)", "g = G/(R+G+B)"),
            (res_ryyb, "RYYB 色度空间 (噪声脸盲)", dm_ryyb, "r' = R/(R+Y+B)", "y' = Y/(R+Y+B)"),
        ], start=1):
            ax = axes[row, col_idx]
            ci, cj = res.cam_chrom[i], res.cam_chrom[j]
            draw_cov_ellipse(ax, ci, res.cam_cov[i], facecolor="#3b82f6", edgecolor="#1d4ed8", alpha=0.25, lw=1.6)
            draw_cov_ellipse(ax, cj, res.cam_cov[j], facecolor="#ef4444", edgecolor="#dc2626", alpha=0.25, lw=1.6)
            ax.scatter([ci[0]], [ci[1]], color="#1d4ed8", s=28, zorder=5)
            ax.scatter([cj[0]], [cj[1]], color="#dc2626", s=28, marker="s", zorder=5)

            mid = 0.5 * (ci + cj)
            span = max(
                np.linalg.norm(ci - cj) * 1.15,
                3.5 * np.sqrt(max(res.cam_cov[i, 0, 0], res.cam_cov[i, 1, 1], res.cam_cov[j, 0, 0], res.cam_cov[j, 1, 1])),
                0.008,
            )
            ax.set_xlim(mid[0] - span, mid[0] + span)
            ax.set_ylim(mid[1] - span, mid[1] + span)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(xlabel, fontsize=8.5)
            ax.set_ylabel(ylabel, fontsize=8.5)
            ax.set_title(f"{title_prefix}｜d_Mahal={dm_val:.2f}", fontsize=9.6, fontweight="bold",
                         color="#15803d" if dm_val > 2.448 else "#b91c1c")
            ax.grid(True, alpha=0.25)

    fig.suptitle("典型“RYYB 脸盲但 RGGB 可分辨”临界配对案例（D56 日光，椭圆为 95% 噪声不确定区）【模拟数据】",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. 主流程执行与报告输出
# =============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 74)
    print("RYYB vs. RGGB 临界光谱（Leonhardt CIC 2015 改进框架）仿真开始")
    print("提示：当前全部传感器与物体光谱均为【模拟/假设数据】")
    print("=" * 74)

    cmf = get_cie1931_cmf(WAVELENGTHS)
    illuminants = build_illuminants(WAVELENGTHS, cmf)
    sensors = load_simulated_sensors(WAVELENGTHS)
    reflectances, categories = generate_simulated_reflectances(WAVELENGTHS, seed=2026)

    # 1) 传感器基本光学诊断
    d56_name = "D56 日光 (5600K)"
    diag_lines = compute_sensor_diagnostics(sensors, illuminants[d56_name])
    print("\n[1] 传感器通道几何与进光量诊断 (D56 白板):")
    for line in diag_lines:
        print(" ", line)

    # 辅助函数：根据目标“RGGB 白板 G 通道电子数”反推统一曝光系数（同光照同曝光时间！）
    def get_exposure_scale(spd: np.ndarray, target_rggb_white_g_e: float) -> float:
        rggb_g_white = np.sum(spd * sensors["RGGB"].ssf[:, 1]) * D_LAMBDA
        return target_rggb_white_g_e / rggb_g_white

    # 2) 反例自检：演示“固定欧氏半径陷阱” vs “噪声协方差马氏距离”
    # 设定基准中光档：单像素白板 G = 3000 e-（4x4 阵元局部色块平均，RGGB 平均色度不确定度 ~0.005，与 Leonhardt Fig. 2 同量级）
    base_white_g = 3000.0
    exp_d56 = get_exposure_scale(illuminants[d56_name], base_white_g)

    print("\n[2] 方法自检（D56 日光）：固定半径陷阱 vs. 噪声协方差马氏距离")
    trap_rows = []
    for key in ("RGGB", "RYYB_LIN", "RYYB"):
        s = sensors[key]
        r_fixed = find_critical_pairs(reflectances, illuminants[d56_name], cmf, s, exp_d56, base_white_g, d56_name, mode="fixed_euclidean", phi_c_fixed=0.005)
        # 极高信噪比近零噪声极限 (1e7 e- 且关闭满阱截断) 检验纯光谱子空间差异
        exp_clean = get_exposure_scale(illuminants[d56_name], 1.0e7)
        r_clean = find_critical_pairs(
            reflectances, illuminants[d56_name], cmf, s, exp_clean, 1.0e7, d56_name,
            mode="mahalanobis", tau_mahal=2.448, apply_clip=False
        )
        r_mahal = find_critical_pairs(reflectances, illuminants[d56_name], cmf, s, exp_d56, base_white_g, d56_name, mode="mahalanobis", tau_mahal=2.448)
        mean_sigma_c = float(np.mean(np.sqrt(r_mahal.cam_cov[:, 0, 0] + r_mahal.cam_cov[:, 1, 1])))
        trap_rows.append((s.name, r_fixed, r_clean, r_mahal))
        print(
            f"  - {s.name:<28s} | 平均色度噪声={mean_sigma_c:.4f}"
            f" | 固定圆(0.005): {r_fixed.pct_critical_spectra:5.1f}% ({r_fixed.n_critical_pairs:4d}对)"
            f" | 近零噪极限: {r_clean.pct_critical_spectra:4.1f}% ({r_clean.n_critical_pairs:3d}对)"
            f" | 含噪马氏距离: {r_mahal.pct_critical_spectra:5.1f}% ({r_mahal.n_critical_pairs:5d}对)"
        )

    # 3) 多光源主对比（基准中光档 white_G = 3000 e-）
    print(f"\n[3] 三种光源下的临界光谱统计（马氏距离判据，单像素白板 G={base_white_g:.0f} e-, 4x4阵元）:")
    results_by_illum: Dict[str, Dict[str, AnalysisResult]] = {}
    for iname, spd in illuminants.items():
        exp_s = get_exposure_scale(spd, base_white_g)
        results_by_illum[iname] = {}
        for key in ("RGGB", "RYYB", "RYYB_LIN"):
            res = find_critical_pairs(reflectances, spd, cmf, sensors[key], exp_s, base_white_g, iname, mode="mahalanobis")
            results_by_illum[iname][key] = res
        r_g = results_by_illum[iname]["RGGB"]
        r_y = results_by_illum[iname]["RYYB"]
        print(
            f"  * {iname:<20s} | RGGB: {r_g.pct_critical_spectra:5.1f}% ({r_g.n_critical_pairs:5d}对, 中位Δu'v'={r_g.median_duv:.4f})"
            f"  VS  RYYB: {r_y.pct_critical_spectra:5.1f}% ({r_y.n_critical_pairs:5d}对, 中位Δu'v'={r_y.median_duv:.4f})"
        )

    # 4) 暗光到亮光曝光扫描（D56：从极暗读出噪声区 15 e- 扫到亮光 12000 e-）
    print("\n[4] 暗光 -> 亮光全档位曝光扫描 (D56 日光，4x4阵元马氏距离):")
    exp_grid = np.array([15, 30, 60, 120, 300, 800, 1800, 3000, 6000, 12000], dtype=float)
    exposure_sweep_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    exposure_pairs_data: Dict[str, np.ndarray] = {}
    for key in ("RGGB", "RYYB", "RYYB_LIN"):
        pcts, pairs = [], []
        for wg in exp_grid:
            es = get_exposure_scale(illuminants[d56_name], wg)
            r = find_critical_pairs(reflectances, illuminants[d56_name], cmf, sensors[key], es, wg, d56_name, mode="mahalanobis")
            pcts.append(r.pct_critical_spectra)
            pairs.append(r.n_critical_pairs)
        exposure_sweep_data[key] = (exp_grid, np.array(pcts))
        exposure_pairs_data[key] = np.array(pairs)
    for idx_e, wg in enumerate(exp_grid):
        p_g = exposure_sweep_data["RGGB"][1][idx_e]
        p_y = exposure_sweep_data["RYYB"][1][idx_e]
        n_g = exposure_pairs_data["RGGB"][idx_e]
        n_y = exposure_pairs_data["RYYB"][idx_e]
        print(
            f"  白板G={wg:6.0f} e- | RGGB={p_g:5.1f}% ({n_g:6d}对) | RYYB={p_y:5.1f}% ({n_y:6d}对)"
            f" | 占比差(RYYB-RGGB)={p_y - p_g:+5.1f}% | 配对倍率={n_y / max(n_g, 1):.2f}x"
        )

    # 5) 挑选 Top-4 “RYYB 严重脸盲（d_M<=2.0）但 RGGB 轻松分辨（d_M>=4.5）”的多样化典型案例
    res_d56_rggb = results_by_illum[d56_name]["RGGB"]
    res_d56_ryyb = results_by_illum[d56_name]["RYYB"]
    top_cases: List[Tuple[int, int, float, float, float]] = []
    if res_d56_ryyb.n_critical_pairs > 0:
        dm_in_rggb = compute_pair_mahalanobis(res_d56_rggb, res_d56_ryyb.pair_i, res_d56_ryyb.pair_j)
        # 按“RYYB 混淆 + RGGB 区分度高 + 人眼色差大”综合排序，并尽量选不同色相区
        cand_mask = (res_d56_ryyb.pair_dmahal <= 2.2) & (dm_in_rggb >= 4.0)
        cand_idx = np.where(cand_mask)[0]
        if len(cand_idx) == 0:
            cand_idx = np.where(dm_in_rggb > 2.448)[0]
        score = res_d56_ryyb.pair_duv[cand_idx] * np.minimum(dm_in_rggb[cand_idx], 12.0) / (res_d56_ryyb.pair_dmahal[cand_idx] + 0.5)
        order = cand_idx[np.argsort(score)[::-1]]

        used_hue_buckets = set()
        used_samples = set()
        for k in order:
            ii = int(res_d56_ryyb.pair_i[k])
            jj = int(res_d56_ryyb.pair_j[k])
            if ii in used_samples or jj in used_samples:
                continue
            hb = int(res_d56_ryyb.hue_deg[ii] // 70)
            if hb in used_hue_buckets and len(top_cases) < 3:
                continue
            used_hue_buckets.add(hb)
            used_samples.add(ii)
            used_samples.add(jj)
            top_cases.append((ii, jj, float(res_d56_ryyb.pair_duv[k]), float(dm_in_rggb[k]), float(res_d56_ryyb.pair_dmahal[k])))
            if len(top_cases) >= 4:
                break

    print("\n[5] Top-4 仅 RYYB 脸盲但 RGGB 可清晰分辨的典型案例 (D56):")
    for idx_c, (ii, jj, duv, dmg, dmy) in enumerate(top_cases, 1):
        print(
            f"  案例{idx_c}: #{ii}({categories[ii]}, h={res_d56_ryyb.hue_deg[ii]:.0f}°) vs #{jj}({categories[jj]}, h={res_d56_ryyb.hue_deg[jj]:.0f}°)"
            f" | 人眼Δu'v'={duv:.4f} | RGGB d_M={dmg:.2f} (分得清) vs RYYB d_M={dmy:.2f} (脸盲)"
        )

    # 6) 生成全部 4 张图表
    f1 = os.path.join(OUTPUT_DIR, "fig1_ssf_and_illuminants.png")
    f2 = os.path.join(OUTPUT_DIR, "fig2_hue_critical_comparison.png")
    f3 = os.path.join(OUTPUT_DIR, "fig3_category_and_exposure_sweep.png")
    f4 = os.path.join(OUTPUT_DIR, "fig4_top_confusion_cases.png")

    plot_fig1_ssf_and_illuminants(WAVELENGTHS, sensors, illuminants, f1)
    plot_fig2_hue_comparison(results_by_illum, f2)
    plot_fig3_category_and_exposure(res_d56_rggb, res_d56_ryyb, categories, exposure_sweep_data, f3)
    plot_fig4_top_cases(WAVELENGTHS, reflectances, categories, illuminants[d56_name], cmf, res_d56_rggb, res_d56_ryyb, top_cases, f4)

    # 7) 写入 Markdown 汇总报告
    report_path = os.path.join(OUTPUT_DIR, "summary_report.md")
    md = [
        "# RYYB vs. RGGB 临界光谱仿真验证报告【模拟/假设数据】",
        "",
        "> **声明**：本报告使用模拟传感器 SSF 与 2,000 条模拟物体光谱，用于验证 Leonhardt (CIC 2015) 方法改造后的有效性及物理规律，不代表量产硬件实测结论。",
        "",
        "## 1. 传感器通道诊断（D56 白板）",
        *diag_lines,
        "",
        "## 2. 方法自检：固定欧氏圆陷阱 vs. 马氏距离判据（D56 日光）",
        "",
        "| 传感器方案 | 固定圆 φ_C=0.005 (易失真) | 近零噪极限 (纯光谱子空间) | 含噪马氏距离 (白板G=3000 e⁻) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for name, rf, rc, rm in trap_rows:
        md.append(
            f"| {name} | {rf.pct_critical_spectra:.1f}% ({rf.n_critical_pairs}对) "
            f"| {rc.pct_critical_spectra:.1f}% ({rc.n_critical_pairs}对) "
            f"| {rm.pct_critical_spectra:.1f}% ({rm.n_critical_pairs}对) |"
        )

    md += [
        "",
        "## 3. 多光源临界光谱对比（马氏距离判据，白板 G=3000 e⁻）",
        "",
        "| 光源 | RGGB 临界样品占比 (配对数) | RYYB 临界样品占比 (配对数) | RYYB-Linear 自检占比 | 差值 (RYYB - RGGB) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for iname in illuminants:
        rg = results_by_illum[iname]["RGGB"]
        ry = results_by_illum[iname]["RYYB"]
        rl = results_by_illum[iname]["RYYB_LIN"]
        md.append(
            f"| {iname} | {rg.pct_critical_spectra:.1f}% ({rg.n_critical_pairs}对) "
            f"| {ry.pct_critical_spectra:.1f}% ({ry.n_critical_pairs}对) "
            f"| {rl.pct_critical_spectra:.1f}% ({rl.n_critical_pairs}对) "
            f"| {ry.pct_critical_spectra - rg.pct_critical_spectra:+.1f}% |"
        )

    md += [
        "",
        "## 4. 生成图表清单",
        "- `fig1_ssf_and_illuminants.png`：模拟 SSF 与光源光谱分布",
        "- `fig2_hue_critical_comparison.png`：色相环死穴对比图（复现 Leonhardt Fig. 6）",
        "- `fig3_category_and_exposure_sweep.png`：物体材质分类 + 暗光到亮光曝光扫描",
        "- `fig4_top_confusion_cases.png`：Top-4 仅 RYYB 脸盲但 RGGB 可分辨的案例（含真实色块与 95% 噪声椭圆）",
    ]
    with open(report_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(md))

    print("\n" + "=" * 74)
    print(f"全部图表与报告已输出至: {OUTPUT_DIR}")
    print("=" * 74)


if __name__ == "__main__":
    main()
