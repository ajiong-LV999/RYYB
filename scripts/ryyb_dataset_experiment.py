# -*- coding: utf-8 -*-
r"""
基于 D:\RYYB\dataset 真实光谱数据的 RYYB vs. RGGB 综合实验脚本
================================================================
完整实现 4 组递进实验（严格遵守 dataset/README.md 与 camera_ssf/README.md 的证据边界）：
  实验 1：传感器光谱形状体检与控制变量分组（含真机 RGGB 基准池 + P30Pro_est 形态核查）
  实验 2：12 种 CIE 标准/LED 光源临界光谱全景扫描（Leonhardt CIC 2015 改进框架）
         - 白平衡欧氏阈值扫描 + 等白板总信号马氏距离（不虚构估读曲线的绝对进光增益）
         - 同步输出 214 色全量 vs. 剔除 train190 中 >1 的 5 列（209 色）稳健性双报
         - 同步输出 400-700nm (10nm 原生点) 跨机型复核
  实验 3：联动 3×3 CCM（train190 拟合 -> test24 ColorChecker 独立测试），
         报告 ΔE*ab 与 CIEDE2000 (ΔE00)，区分“线性算法没调好”与“硬件临界脸盲”
  实验 4：挖掘并可视化 Top-5 “仅 RYYB（及控制变量 Ctrl_RYYB）混淆、但 RGGB 可分辨”的真实色块对

证据边界声明：
  - ssf_fig14.csv 为华为研究刊物图 14 估读，绝对 QE 尺度未知，不用于推算量产通光量增益；
  - 含噪马氏距离实验采用“等白板总电子数”参数假设以公平比较光谱形状与条件数，
    另附假设 Y 多收光 +35% 的情景敏感性对照并明确标注。
"""

from __future__ import annotations

import os
import csv
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "dataset_leonhardt_ryyb")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(OUTPUT_DIR, ".mplconfig"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ColorChecker 24 色标准名称（与 test24.csv 列序 A1..F1, A2..F2, A3..F3, A4..F4 一一对应）
CC24_CN_NAMES = {
    "A1": "A1 深肤色", "B1": "B1 浅肤色", "C1": "C1 蓝天", "D1": "D1 树叶", "E1": "E1 蓝花", "F1": "F1 蓝绿",
    "A2": "A2 橙色", "B2": "B2 紫蓝", "C2": "C2 中红", "D2": "D2 紫色", "E2": "E2 黄绿", "F2": "F2 橙黄",
    "A3": "A3 蓝色", "B3": "B3 绿色", "C3": "C3 红色", "D3": "D3 黄色", "E3": "E3 品红", "F3": "F3 青色",
    "A4": "A4 白", "B4": "B4 灰8", "C4": "C4 灰6.5", "D4": "D4 灰5", "E4": "E4 灰3.5", "F4": "F4 黑",
}

TRAIN190_GT1_PATCHES = {"patch85", "patch89", "patch114", "patch125", "patch128"}


# =============================================================================
# 1. 数据加载（严格按 README 格式读取全部真实 CSV）
# =============================================================================
def load_csv_table(path: str) -> Tuple[List[str], np.ndarray]:
    with open(path, "r", encoding="utf-8-sig") as f:
        header = [h.strip() for h in f.readline().strip().split(",")]
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return header, data


def load_camera_ssf_pool(path: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """读取 camera_ssf/spectra.csv -> {id: (wl_nm, ssf[N, 3] 顺序为 R, middle, B)}"""
    grouped = defaultdict(list)
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            grouped[row["id"].strip()].append([
                float(row["nm"]), float(row["R"]), float(row["middle"]), float(row["B"])
            ])
    out = {}
    for cid, rows in grouped.items():
        arr = np.array(rows, dtype=np.float64)
        order = np.argsort(arr[:, 0])
        arr = arr[order]
        out[cid] = (arr[:, 0], arr[:, 1:4])
    return out


def interp_matrix(src_wl: np.ndarray, src_mat: np.ndarray, dst_wl: np.ndarray) -> np.ndarray:
    """将 [N_src, K] 矩阵逐列线性插值到目标波长网格 dst_wl"""
    return np.column_stack([np.interp(dst_wl, src_wl, src_mat[:, k]) for k in range(src_mat.shape[1])])


def load_all_dataset_on_grid(target_wl: np.ndarray):
    """在指定共同波长网格 target_wl 上加载 CMF、12 种光源、214 条真实色卡与各传感器 SSF"""
    d_wl = float(target_wl[1] - target_wl[0])

    # 1) CIE 1931 2° CMF
    _, cmf_raw = load_csv_table(os.path.join(DATASET_DIR, "cmf.csv"))
    cmf = interp_matrix(cmf_raw[:, 0], cmf_raw[:, 1:4], target_wl)

    # 2) 12 种光源（统一按理想白板 CIE Y = 100 归一化）
    l_hdr, l_raw = load_csv_table(os.path.join(DATASET_DIR, "lights.csv"))
    l_names = l_hdr[1:]
    l_mat = interp_matrix(l_raw[:, 0], l_raw[:, 1:], target_wl)
    lights: Dict[str, np.ndarray] = {}
    for idx, lname in enumerate(l_names):
        spd = l_mat[:, idx]
        y_w = np.sum(spd * cmf[:, 1]) * d_wl
        lights[lname] = spd * (100.0 / y_w)

    # 3) train190 + test24 真实反射率
    tr_hdr, tr_raw = load_csv_table(os.path.join(DATASET_DIR, "train190.csv"))
    t24_hdr, t24_raw = load_csv_table(os.path.join(DATASET_DIR, "test24.csv"))
    tr_names = tr_hdr[1:]
    t24_names = t24_hdr[1:]

    R_tr = interp_matrix(tr_raw[:, 0], tr_raw[:, 1:], target_wl).T      # [190, N_wl]
    R_24 = interp_matrix(t24_raw[:, 0], t24_raw[:, 1:], target_wl).T    # [24, N_wl]
    R_all = np.vstack([R_tr, R_24])                                     # [214, N_wl]
    all_names = tr_names + t24_names
    all_sources = ["train190"] * len(tr_names) + ["test24"] * len(t24_names)
    clean_mask = np.array([nm not in TRAIN190_GT1_PATCHES for nm in all_names], dtype=bool)

    # 4) ssf_fig14.csv + camera_ssf 真机池
    _, ssf14_raw = load_csv_table(os.path.join(DATASET_DIR, "ssf_fig14.csv"))
    ssf14 = interp_matrix(ssf14_raw[:, 0], ssf14_raw[:, 1:7], target_wl)
    fig14_rggb = ssf14[:, 0:3]
    fig14_ryyb = ssf14[:, 3:6]

    # 严格控制变量版：沿用 fig14_RGGB 的 R、B，仅把 G 替换为 fig14_RYYB 的 Y
    ctrl_ryyb = np.column_stack([fig14_rggb[:, 0], fig14_ryyb[:, 1], fig14_rggb[:, 2]])

    # 线性反例自检：沿用 fig14_RGGB 的 R、B，构造 Y_lin = G + alpha * R 使其 cos(R, Y_lin) == cos(R, Y_ctrl)
    r_v, g_v, y_v = fig14_rggb[:, 0], fig14_rggb[:, 1], fig14_ryyb[:, 1]
    target_cos = float(np.dot(r_v, y_v) / (np.linalg.norm(r_v) * np.linalg.norm(y_v)))
    alphas = np.linspace(0.0, 2.0, 2001)
    best_alpha = 0.5
    best_diff = 1e9
    for a in alphas:
        cand = g_v + a * r_v
        c_val = float(np.dot(r_v, cand) / (np.linalg.norm(r_v) * np.linalg.norm(cand)))
        if abs(c_val - target_cos) < best_diff:
            best_diff = abs(c_val - target_cos)
            best_alpha = float(a)
    sanity_lin = np.column_stack([r_v, g_v + best_alpha * r_v, fig14_rggb[:, 2]])

    cam_pool_raw = load_camera_ssf_pool(os.path.join(DATASET_DIR, "camera_ssf", "spectra.csv"))
    cam_pool = {}
    for cid, (c_wl, c_ssf) in cam_pool_raw.items():
        if c_wl[0] <= target_wl[0] + 1e-6 and c_wl[-1] >= target_wl[-1] - 1e-6:
            cam_pool[cid] = interp_matrix(c_wl, c_ssf, target_wl)

    return {
        "wl": target_wl,
        "d_wl": d_wl,
        "cmf": cmf,
        "lights": lights,
        "R_tr": R_tr,
        "R_24": R_24,
        "R_all": R_all,
        "tr_names": tr_names,
        "t24_names": t24_names,
        "all_names": all_names,
        "all_sources": all_sources,
        "clean_mask": clean_mask,
        "fig14_rggb": fig14_rggb,
        "fig14_ryyb": fig14_ryyb,
        "ctrl_ryyb": ctrl_ryyb,
        "sanity_lin": sanity_lin,
        "sanity_alpha": best_alpha,
        "cam_pool": cam_pool,
    }


# =============================================================================
# 2. 标准色度学函数（u'v'、Lab/LCh、ΔE*ab、CIEDE2000 ΔE00、Bradford sRGB）
# =============================================================================
def xyz_to_uv_prime(xyz: np.ndarray) -> np.ndarray:
    denom = np.maximum(xyz[..., 0] + 15.0 * xyz[..., 1] + 3.0 * xyz[..., 2], 1e-12)
    return np.stack([4.0 * xyz[..., 0] / denom, 9.0 * xyz[..., 1] / denom], axis=-1)


def xyz_to_lab(xyz: np.ndarray, white_xyz: np.ndarray) -> np.ndarray:
    scaled = np.maximum(xyz / white_xyz[None, :], 0.0)
    delta = 6.0 / 29.0
    f = np.where(scaled > delta**3, np.cbrt(scaled), scaled / (3.0 * delta**2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def delta_e_ab(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    return np.linalg.norm(lab1 - lab2, axis=-1)


def delta_e_2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """精确 CIEDE2000 色差公式（Sharma, Wu & Dalal 2005）"""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0**7)))

    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2
    C1_p = np.hypot(a1_p, b1)
    C2_p = np.hypot(a2_p, b2)

    h1_p = np.degrees(np.arctan2(b1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(b2, a2_p)) % 360.0

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    dh_raw = h2_p - h1_p
    dh_p = np.where(np.abs(dh_raw) <= 180.0, dh_raw, np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0))
    dh_p = np.where((C1_p * C2_p) == 0.0, 0.0, dh_p)
    dH_p = 2.0 * np.sqrt(C1_p * C2_p) * np.sin(np.radians(0.5 * dh_p))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)

    h_sum = h1_p + h2_p
    h_bar_p = np.where(
        (C1_p * C2_p) == 0.0,
        h_sum,
        np.where(
            np.abs(h1_p - h2_p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p**7
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0**7))
    S_L = 1.0 + (0.015 * (L_bar_p - 50.0) ** 2) / np.sqrt(20.0 + (L_bar_p - 50.0) ** 2)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    tL = dL_p / S_L
    tC = dC_p / S_C
    tH = dH_p / S_H
    return np.sqrt(np.maximum(tL * tL + tC * tC + tH * tH + R_T * tC * tH, 0.0))


def xyz_to_srgb_adapted(xyz: np.ndarray, src_white: np.ndarray) -> np.ndarray:
    d65_white = np.array([95.047, 100.000, 108.883])
    M_b = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
    M_adapt = np.linalg.inv(M_b) @ np.diag((M_b @ d65_white) / (M_b @ src_white)) @ M_b
    xyz_d65 = (xyz @ M_adapt.T) / 100.0
    M_srgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    lin = np.clip(xyz_d65 @ M_srgb.T, 0.0, 1.0)
    return np.clip(np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055), 0.0, 1.0)


# =============================================================================
# 3. 临界光谱分析核心（等白板总电子数马氏距离 + 白平衡欧氏阈值扫描）
# =============================================================================
@dataclass
class CriticalResult:
    n_samples: int
    cam_chrom: np.ndarray       # [N, 2]
    cam_cov: np.ndarray         # [N, 2, 2]
    uv: np.ndarray              # [N, 2]
    hue: np.ndarray             # [N]
    pair_i: np.ndarray
    pair_j: np.ndarray
    pair_duv: np.ndarray
    pair_dist: np.ndarray
    n_pairs: int
    n_crit_samples: int
    pct_crit_samples: float
    median_duv: float
    p95_duv: float
    max_duv_per_sample: np.ndarray  # [N], 0 if not in any critical pair


def compute_camera_chrom_and_cov(
    R: np.ndarray,
    spd: np.ndarray,
    ssf: np.ndarray,
    d_wl: float,
    white_quad_electrons: float = 12000.0,
    n_quads_avg: int = 16,
    read_noise_e: float = 2.5,
    extra_gain_mult: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    因 ssf_fig14 绝对尺度未知，默认将每个传感器 2x2 阵元在当前光源白板上的总电子数
    (W_R + 2*W_M + W_B) 统一标定为 white_quad_electrons * extra_gain_mult，
    保留各传感器内部 R:M:B 比例而不凭空捏造绝对 QE 增益。
    """
    Q_T = spd[:, None] * ssf * d_wl
    raw = np.maximum(R @ Q_T, 1e-9)                      # [N, 3]
    white_raw = np.sum(Q_T, axis=0)                      # [3]
    quad_mult = np.array([1.0, 2.0, 1.0])
    quad_white_sum = float(np.sum(white_raw * quad_mult))
    scale = (white_quad_electrons * extra_gain_mult) / quad_white_sum
    sig = np.maximum(raw * scale, 1e-6)                  # 每像素电子数 [N, 3]

    var_s = (sig + read_noise_e**2) / (n_quads_avg * quad_mult[None, :])
    T = np.sum(sig, axis=1)
    c0, c1 = sig[:, 0] / T, sig[:, 1] / T
    chrom = np.stack([c0, c1], axis=-1)

    inv_T2 = 1.0 / (T * T)
    j00, j01 = (T - sig[:, 0]) * inv_T2, -sig[:, 0] * inv_T2
    j10, j11 = -sig[:, 1] * inv_T2, (T - sig[:, 1]) * inv_T2
    v0, v1, v2 = var_s[:, 0], var_s[:, 1], var_s[:, 2]

    cov = np.empty((len(R), 2, 2), dtype=np.float64)
    cov[:, 0, 0] = j00 * j00 * v0 + j01 * j01 * (v1 + v2)
    cov[:, 1, 1] = j10 * j10 * (v0 + v2) + j11 * j11 * v1
    cov[:, 0, 1] = j00 * j10 * v0 + j01 * j11 * v1 + j01 * j10 * v2
    cov[:, 1, 0] = cov[:, 0, 1]
    return sig, chrom, cov


def analyze_critical_spectra(
    R: np.ndarray,
    spd: np.ndarray,
    cmf: np.ndarray,
    ssf: np.ndarray,
    d_wl: float,
    phi_h: float = 0.011,
    mode: str = "mahalanobis",
    tau_mahal: float = 2.448,
    phi_c_wb: float = 0.008,
    white_quad_electrons: float = 12000.0,
    n_quads_avg: int = 16,
    read_noise_e: float = 2.5,
    extra_gain_mult: float = 1.0,
) -> CriticalResult:
    N = len(R)
    P_T = spd[:, None] * cmf * d_wl
    xyz = R @ P_T
    white_xyz = np.sum(P_T, axis=0)
    uv = xyz_to_uv_prime(xyz)
    lab = xyz_to_lab(xyz, white_xyz)
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0

    sig, chrom, cov = compute_camera_chrom_and_cov(
        R, spd, ssf, d_wl, white_quad_electrons, n_quads_avg, read_noise_e, extra_gain_mult
    )

    iu, ju = np.triu_indices(N, 1)
    duv = np.hypot(uv[iu, 0] - uv[ju, 0], uv[iu, 1] - uv[ju, 1])
    mask_g = duv >= phi_h

    if mode == "wb_euclidean":
        white_sig = np.sum(spd[:, None] * ssf * d_wl, axis=0)
        raw = np.maximum(R @ (spd[:, None] * ssf * d_wl), 1e-9)
        wb_sig = raw / white_sig[None, :]
        wb_c = wb_sig[:, :2] / np.sum(wb_sig, axis=1, keepdims=True)
        dist = np.hypot(wb_c[iu, 0] - wb_c[ju, 0], wb_c[iu, 1] - wb_c[ju, 1])
        mask_f = dist <= phi_c_wb
    else:
        dx = chrom[iu, 0] - chrom[ju, 0]
        dy = chrom[iu, 1] - chrom[ju, 1]
        a = cov[iu, 0, 0] + cov[ju, 0, 0]
        d = cov[iu, 1, 1] + cov[ju, 1, 1]
        b = cov[iu, 0, 1] + cov[ju, 0, 1]
        det = np.maximum(a * d - b * b, 1e-24)
        dist = np.sqrt((d * dx * dx - 2.0 * b * dx * dy + a * dy * dy) / det)
        mask_f = dist <= tau_mahal

    hit = mask_g & mask_f
    pi, pj, pduv, pdist = iu[hit], ju[hit], duv[hit], dist[hit]
    max_duv_sample = np.zeros(N, dtype=np.float64)
    for i_idx, j_idx, dv in zip(pi, pj, pduv):
        if dv > max_duv_sample[i_idx]:
            max_duv_sample[i_idx] = dv
        if dv > max_duv_sample[j_idx]:
            max_duv_sample[j_idx] = dv

    n_crit = int(np.sum(max_duv_sample > 0))
    return CriticalResult(
        n_samples=N,
        cam_chrom=chrom,
        cam_cov=cov,
        uv=uv,
        hue=hue,
        pair_i=pi,
        pair_j=pj,
        pair_duv=pduv,
        pair_dist=pdist,
        n_pairs=int(len(pi)),
        n_crit_samples=n_crit,
        pct_crit_samples=100.0 * n_crit / N,
        median_duv=float(np.median(pduv)) if len(pduv) else 0.0,
        p95_duv=float(np.percentile(pduv, 95)) if len(pduv) else 0.0,
        max_duv_per_sample=max_duv_sample,
    )


def eval_pair_mahal(res: CriticalResult, idx_i: np.ndarray, idx_j: np.ndarray) -> np.ndarray:
    dx = res.cam_chrom[idx_i, 0] - res.cam_chrom[idx_j, 0]
    dy = res.cam_chrom[idx_i, 1] - res.cam_chrom[idx_j, 1]
    a = res.cam_cov[idx_i, 0, 0] + res.cam_cov[idx_j, 0, 0]
    d = res.cam_cov[idx_i, 1, 1] + res.cam_cov[idx_j, 1, 1]
    b = res.cam_cov[idx_i, 0, 1] + res.cam_cov[idx_j, 0, 1]
    det = np.maximum(a * d - b * b, 1e-24)
    return np.sqrt((d * dx * dx - 2.0 * b * dx * dy + a * dy * dy) / det)


# =============================================================================
# 4. 实验 3：3×3 CCM 拟合与色差评估（train190 拟合 -> test24 独立测试）
# =============================================================================
def fit_and_eval_ccm(
    R_train: np.ndarray,
    R_test: np.ndarray,
    spd: np.ndarray,
    cmf: np.ndarray,
    ssf: np.ndarray,
    d_wl: float,
) -> Dict[str, np.ndarray]:
    P_T = spd[:, None] * cmf * d_wl
    Q_T = spd[:, None] * ssf * d_wl
    white_xyz = np.sum(P_T, axis=0)

    xyz_tr = R_train @ P_T
    cam_tr = R_train @ Q_T
    # 最小二乘 3x3 CCM: cam_tr @ M ≈ xyz_tr
    M, _, _, _ = np.linalg.lstsq(cam_tr, xyz_tr, rcond=None)

    xyz_te = R_test @ P_T
    xyz_te_hat = np.maximum((R_test @ Q_T) @ M, 0.0)
    lab_te = xyz_to_lab(xyz_te, white_xyz)
    lab_te_hat = xyz_to_lab(xyz_te_hat, white_xyz)

    xyz_tr_hat = np.maximum(cam_tr @ M, 0.0)
    lab_tr = xyz_to_lab(xyz_tr, white_xyz)
    lab_tr_hat = xyz_to_lab(xyz_tr_hat, white_xyz)

    return {
        "M": M,
        "test_de_ab": delta_e_ab(lab_te, lab_te_hat),
        "test_de00": delta_e_2000(lab_te, lab_te_hat),
        "train_de_ab": delta_e_ab(lab_tr, lab_tr_hat),
        "train_de00": delta_e_2000(lab_tr, lab_tr_hat),
    }


# =============================================================================
# 5. 绘图函数（4 张核心实验图）
# =============================================================================
def plot_fig1_real_ssf_and_lights(ds, sensors_main: Dict[str, np.ndarray], save_path: str):
    wl = ds["wl"]
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.9), dpi=160)

    # 左图：中间通道对比（峰值归一化，直观展示 G 与 Y 的光谱指纹差异）
    ax = axes[0]
    def norm_mid(s):
        return s[:, 1] / np.max(s[:, 1])

    ax.plot(wl, norm_mid(sensors_main["fig14_RYYB"]), color="#d97706", lw=2.8, label="fig14_RYYB: 宽带 Y (峰560nm, 唯一RYYB)")
    ax.plot(wl, norm_mid(sensors_main["fig14_RGGB"]), color="#16a34a", lw=2.3, label="fig14_RGGB: 示意图 G (峰530nm)")
    ax.plot(wl, norm_mid(sensors_main["Sanity_Linear"]), color="#64748b", lw=1.6, ls="--",
            label=f"Sanity_Linear: G+{ds['sanity_alpha']:.2f}R (自检)")
    ax.plot(wl, norm_mid(sensors_main["iPhone_15_Pro_Max"]), color="#0284c7", lw=1.9, label="iPhone 15 Pro Max (一手实测 RGGB)")
    ax.plot(wl, norm_mid(sensors_main["Mate20Pro"]), color="#7c3aed", lw=1.7, ls="-.", label="Huawei Mate 20 Pro (报道实测 RGGB)")
    ax.plot(wl, norm_mid(sensors_main["Canon_R5"]), color="#0f766e", lw=1.6, ls=":", label="Canon EOS R5 (一手实测 RGGB)")
    ax.axvspan(600, 640, color="#fee2e2", alpha=0.45, label="600-640nm 红光区 (区分Y与G指纹窗)")
    ax.set_title("各传感器中间通道光谱指纹对比 (380-730nm 峰值归一化)", fontsize=11, fontweight="bold")
    ax.set_xlabel("波长 λ (nm)")
    ax.set_ylabel("峰值归一化相对灵敏度")
    ax.set_xlim(380, 730)
    ax.set_ylim(-0.02, 1.08)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left")

    # 右图：代表性 CIE 光源 SPD
    ax = axes[1]
    show_lights = [
        ("D65", "#0284c7", "-", "D65 标准日光"),
        ("A", "#ea580c", "-", "A 钨丝灯 (2856K)"),
        ("LED-B3", "#16a34a", "-", "LED-B3 (蓝芯+黄粉)"),
        ("LED-BH1", "#a16207", "--", "LED-BH1 (混合红蓝粉)"),
        ("LED-RGB1", "#dc2626", "-", "LED-RGB1 (窄带三基色)"),
        ("LED-V1", "#7c3aed", "-.", "LED-V1 (紫芯激发)"),
    ]
    for lname, col, ls, lbl in show_lights:
        spd = ds["lights"][lname]
        ax.plot(wl, spd / np.max(spd), color=col, ls=ls, lw=2.0, label=lbl)
    ax.set_title("dataset/lights.csv 代表性 CIE 标准与 LED 光源", fontsize=11, fontweight="bold")
    ax.set_xlabel("波长 λ (nm)")
    ax.set_ylabel("峰值归一化相对功率")
    ax.set_xlim(380, 730)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3, loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_heatmap_and_sweeps(
    illum_names: List[str],
    sensor_order: List[str],
    sensor_labels: Dict[str, str],
    heat_pairs: np.ndarray,
    sweep_phi: np.ndarray,
    sweep_results: Dict[str, Dict[str, np.ndarray]],
    save_path: str,
):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=160, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # 左图：12 光源 × 传感器 临界配对数热力图
    ax = axes[0]
    im = ax.imshow(heat_pairs, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(sensor_order)))
    ax.set_xticklabels([sensor_labels[k] for k in sensor_order], rotation=24, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(illum_names)))
    ax.set_yticklabels(illum_names, fontsize=9)
    vmax = np.max(heat_pairs)
    for r in range(len(illum_names)):
        for c in range(len(sensor_order)):
            val = int(heat_pairs[r, c])
            ax.text(c, r, str(val), ha="center", va="center", fontsize=8.2,
                    color="white" if val > 0.58 * vmax else "#1e293b", fontweight="bold" if c in (1, 2) else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("临界光谱配对数 |Z| (214色全量)")
    ax.set_title("实验2：12种 CIE 光源 × 传感器临界配对热力图\n(等白板总电子数 12000e- 马氏距离判据)", fontsize=10.5, fontweight="bold")

    # 右图：白平衡欧氏距离阈值扫描（D65, A, LED-RGB1）
    ax = axes[1]
    styles = [
        ("D65", "fig14_RGGB", "#16a34a", "--", "D65 - fig14_RGGB"),
        ("D65", "Ctrl_RYYB", "#15803d", "-", "D65 - Ctrl_RYYB (仅换G->Y)"),
        ("A", "fig14_RGGB", "#fb923c", "--", "A钨丝 - fig14_RGGB"),
        ("A", "Ctrl_RYYB", "#ea580c", "-", "A钨丝 - Ctrl_RYYB (仅换G->Y)"),
        ("LED-RGB1", "fig14_RGGB", "#a78bfa", "--", "LED-RGB1 - fig14_RGGB"),
        ("LED-RGB1", "Ctrl_RYYB", "#7c3aed", "-", "LED-RGB1 - Ctrl_RYYB (仅换G->Y)"),
    ]
    for iname, skey, col, ls, lbl in styles:
        ax.plot(sweep_phi, sweep_results[iname][skey], color=col, ls=ls, lw=2.2, marker="o", ms=4, label=lbl)
    ax.axvline(0.005, color="#94a3b8", ls=":", lw=1.2, label="Leonhardt 原文 φ_C=0.005")
    ax.set_xlabel("白平衡相机色度阈值 φ_C")
    ax.set_ylabel("临界光谱配对数 |Z| (214色)")
    ax.set_title("阈值敏感性扫描：验证排序是否随阈值翻转\n(虚线=RGGB，实线=仅换G->Y的Ctrl_RYYB)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left")

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_ccm_vs_critical(
    t24_names: List[str],
    ccm_d65: Dict[str, Dict[str, np.ndarray]],
    ccm_a: Dict[str, Dict[str, np.ndarray]],
    crit_a_ctrl: CriticalResult,
    crit_a_rggb: CriticalResult,
    save_path: str,
):
    fig, axes = plt.subplots(2, 1, figsize=(14.2, 8.2), dpi=160, gridspec_kw={"height_ratios": [1.1, 1.0]})

    # 上图：A 钨丝灯下 ColorChecker 24 色逐块 CIEDE2000 对比，并标注命中临界表 Z 的色块
    ax = axes[0]
    x = np.arange(len(t24_names))
    w = 0.25
    de_rggb = ccm_a["fig14_RGGB"]["test_de00"]
    de_ctrl = ccm_a["Ctrl_RYYB"]["test_de00"]
    de_ryyb = ccm_a["fig14_RYYB"]["test_de00"]
    de_ip15 = ccm_a["iPhone_15_Pro_Max"]["test_de00"]

    ax.bar(x - 1.5 * w, de_ip15, width=w, color="#0284c7", alpha=0.82, label="iPhone 15 Pro Max (实测RGGB)")
    ax.bar(x - 0.5 * w, de_rggb, width=w, color="#16a34a", alpha=0.88, label="fig14_RGGB")
    ax.bar(x + 0.5 * w, de_ctrl, width=w, color="#f59e0b", alpha=0.90, label="Ctrl_RYYB (仅换G->Y)")
    ax.bar(x + 1.5 * w, de_ryyb, width=w, color="#dc2626", alpha=0.85, label="fig14_RYYB (原图)")

    # 标出在 A 光源 214 色中命中 Ctrl_RYYB 临界表 Z 的 test24 色块（索引 190..213）
    hit_ctrl_24 = crit_a_ctrl.max_duv_per_sample[190:] > 0
    for idx_p in range(24):
        if hit_ctrl_24[idx_p]:
            top_y = max(de_rggb[idx_p], de_ctrl[idx_p], de_ryyb[idx_p], de_ip15[idx_p])
            ax.text(idx_p, top_y + 0.15, "★Z", ha="center", va="bottom", fontsize=7.8, color="#b91c1c", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([CC24_CN_NAMES[n] for n in t24_names], rotation=35, ha="right", fontsize=8.3)
    ax.set_ylabel("3×3 CCM 测试色差 ΔE00")
    ax.set_ylim(0, max(np.max(de_ryyb), np.max(de_ctrl), np.max(de_rggb)) + 1.1)
    ax.set_title("实验3（A 钨丝灯）：ColorChecker 24色逐块 3×3 CCM 色差 ΔE00（★Z 表示在214色中落入 Ctrl_RYYB 临界混淆表）",
                 fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, ncol=4, loc="upper right")

    # 下图：214 色（190 训练 + 24 测试）在 A 光源下的“CCM 误差 vs. 临界最大 Δu'v'”诊断散点图
    ax = axes[1]
    de_all_ctrl = np.concatenate([ccm_a["Ctrl_RYYB"]["train_de00"], ccm_a["Ctrl_RYYB"]["test_de00"]])
    de_all_rggb = np.concatenate([ccm_a["fig14_RGGB"]["train_de00"], ccm_a["fig14_RGGB"]["test_de00"]])

    ax.scatter(de_all_rggb, crit_a_rggb.max_duv_per_sample, s=26, color="#16a34a", alpha=0.55, label="fig14_RGGB (214色)")
    ax.scatter(de_all_ctrl, crit_a_ctrl.max_duv_per_sample, s=30, color="#d97706", alpha=0.65, marker="^", label="Ctrl_RYYB (214色)")
    ax.axhline(0.011, color="#dc2626", ls="--", lw=1.2, label="人眼明显分辨线 φ_H=0.011 (上方=硬件临界脸盲区)")
    ax.axvline(3.0, color="#64748b", ls=":", lw=1.2, label="ΔE00 = 3.0 参考线")

    ax.text(0.5, 0.032, "① 低CCM误差但落入临界区\n(局部存在同色异谱隐患)", fontsize=8.5, color="#9a3412",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fff7ed", ec="#fdba74"))
    ax.text(4.2, 0.032, "② 高CCM误差 + 硬件临界脸盲\n(双杀：换非线性算法也难救)", fontsize=8.5, color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5"))
    ax.text(4.2, 0.002, "③ 高CCM误差但未落入临界区\n(输入可分：换多项式/3D LUT有望挽救)", fontsize=8.5, color="#1e40af",
            bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd"))

    ax.set_xlabel("3×3 线性 CCM 色差 ΔE00 (A 钨丝灯)")
    ax.set_ylabel("临界配对最大人眼色度差 Δu'v' (0=未混淆)")
    ax.set_title("区分“算法拟合不够” vs “硬件输入脸盲”（214 条真实光谱，A 钨丝灯）", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3, loc="center right")

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_real_top_cases(
    wl: np.ndarray,
    R_all: np.ndarray,
    all_names: List[str],
    spd: np.ndarray,
    cmf: np.ndarray,
    d_wl: float,
    res_rggb: CriticalResult,
    res_ctrl: CriticalResult,
    cases: List[Tuple[int, int, float, float, float, float]],
    illum_title: str,
    save_path: str,
):
    if not cases:
        return
    P_T = spd[:, None] * cmf * d_wl
    white_xyz = np.sum(P_T, axis=0)
    n_cases = len(cases)
    fig, axes = plt.subplots(n_cases, 3, figsize=(13.8, 3.2 * n_cases), dpi=160)
    if n_cases == 1:
        axes = axes[None, :]

    def draw_ell(ax, mean, cov, **kwargs):
        vals, vecs = np.linalg.eigh(cov)
        vals = np.maximum(vals, 1e-18)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        ang = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        ax.add_patch(Ellipse(xy=mean, width=2 * 2.448 * np.sqrt(vals[0]), height=2 * 2.448 * np.sqrt(vals[1]), angle=ang, **kwargs))

    def fmt_name(idx: int) -> str:
        nm = all_names[idx]
        return CC24_CN_NAMES.get(nm, nm)

    for row, (i, j, duv, dm_rggb, dm_ctrl, dm_ip15) in enumerate(cases):
        srgb_i = xyz_to_srgb_adapted(R_all[i:i+1] @ P_T, white_xyz)[0]
        srgb_j = xyz_to_srgb_adapted(R_all[j:j+1] @ P_T, white_xyz)[0]

        ax0 = axes[row, 0]
        ax0.plot(wl, R_all[i], color="#1d4ed8", lw=2.2, label=f"{fmt_name(i)} (h={res_ctrl.hue[i]:.0f}°)")
        ax0.plot(wl, R_all[j], color="#dc2626", lw=2.2, ls="--", label=f"{fmt_name(j)} (h={res_ctrl.hue[j]:.0f}°)")
        ax0.set_xlim(380, 730)
        ax0.set_ylim(0, max(1.05, float(max(R_all[i].max(), R_all[j].max())) + 0.08))
        ax0.set_ylabel("反射率 R(λ)")
        if row == n_cases - 1:
            ax0.set_xlabel("波长 λ (nm)")
        ax0.grid(True, alpha=0.25)
        ax0.legend(fontsize=7.8, loc="upper left")
        ax0.set_title(f"案例{row+1}｜人眼 Δu'v'={duv:.4f} (≈{duv/0.0011:.0f}步MacAdam)", fontsize=9.5, fontweight="bold")

        inset = ax0.inset_axes([0.67, 0.08, 0.29, 0.29])
        inset.add_patch(Rectangle((0.0, 0.0), 0.5, 1.0, facecolor=srgb_i, edgecolor="#1e293b", lw=1.0))
        inset.add_patch(Rectangle((0.5, 0.0), 0.5, 1.0, facecolor=srgb_j, edgecolor="#1e293b", lw=1.0))
        inset.text(0.25, 0.5, all_names[i], ha="center", va="center", fontsize=6.5,
                   color="white" if np.mean(srgb_i) < 0.45 else "black", fontweight="bold")
        inset.text(0.75, 0.5, all_names[j], ha="center", va="center", fontsize=6.5,
                   color="white" if np.mean(srgb_j) < 0.45 else "black", fontweight="bold")
        inset.set_xlim(0, 1)
        inset.set_ylim(0, 1)
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_title("人眼真实色块", fontsize=7.2, pad=2)

        for col_idx, (res, label, dm_val, xl, yl) in enumerate([
            (res_rggb, f"fig14_RGGB (分得清, iP15 d_M={dm_ip15:.1f})", dm_rggb, "r = R/(R+G+B)", "g = G/(R+G+B)"),
            (res_ctrl, "Ctrl_RYYB (仅换G->Y即脸盲)", dm_ctrl, "r' = R/(R+Y+B)", "y' = Y/(R+Y+B)"),
        ], start=1):
            ax = axes[row, col_idx]
            ci, cj = res.cam_chrom[i], res.cam_chrom[j]
            draw_ell(ax, ci, res.cam_cov[i], facecolor="#3b82f6", edgecolor="#1d4ed8", alpha=0.25, lw=1.6)
            draw_ell(ax, cj, res.cam_cov[j], facecolor="#ef4444", edgecolor="#dc2626", alpha=0.25, lw=1.6)
            ax.scatter([ci[0]], [ci[1]], color="#1d4ed8", s=26, zorder=5)
            ax.scatter([cj[0]], [cj[1]], color="#dc2626", s=26, marker="s", zorder=5)

            mid = 0.5 * (ci + cj)
            span = max(
                np.linalg.norm(ci - cj) * 1.15,
                3.5 * np.sqrt(max(res.cam_cov[i, 0, 0], res.cam_cov[i, 1, 1], res.cam_cov[j, 0, 0], res.cam_cov[j, 1, 1])),
                0.008,
            )
            ax.set_xlim(mid[0] - span, mid[0] + span)
            ax.set_ylim(mid[1] - span, mid[1] + span)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(xl, fontsize=8.3)
            ax.set_ylabel(yl, fontsize=8.3)
            ax.set_title(f"{label}｜d_M={dm_val:.2f}", fontsize=9.2, fontweight="bold",
                         color="#15803d" if dm_val > 2.448 else "#b91c1c")
            ax.grid(True, alpha=0.25)

    fig.suptitle(f"实验4：真实色卡中“仅因 G->Y 沦为脸盲、但 RGGB 可分辨”的 Top-{n_cases} 案例（{illum_title}，椭圆为95%噪声区）",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. 主流程：串联实验 1–4 并输出终端摘要 + Markdown 完整报告
# =============================================================================
def main():
    print("=" * 78)
    print("基于 D:\\RYYB\\dataset 真实数据的 RYYB vs. RGGB 综合实验 (实验 1-4)")
    print("=" * 78)

    # 主网格：380-730 nm 每 5 nm（71点，与 ssf_fig14 原生网格完全一致）
    wl_main = np.arange(380.0, 735.0, 5.0)
    ds = load_all_dataset_on_grid(wl_main)

    sensors_main = {
        "fig14_RGGB": ds["fig14_rggb"],
        "fig14_RYYB": ds["fig14_ryyb"],
        "Ctrl_RYYB": ds["ctrl_ryyb"],
        "Sanity_Linear": ds["sanity_lin"],
        "iPhone_15_Pro_Max": ds["cam_pool"]["iPhone_15_Pro_Max"],
        "Mate20Pro": ds["cam_pool"]["Mate20Pro"],
        "Canon_R5": ds["cam_pool"]["Canon_R5"],
    }
    sensor_labels = {
        "fig14_RGGB": "fig14_RGGB",
        "fig14_RYYB": "fig14_RYYB\n(原图)",
        "Ctrl_RYYB": "Ctrl_RYYB\n(仅换G->Y)",
        "Sanity_Linear": "Sanity_Lin\n(线性自检)",
        "iPhone_15_Pro_Max": "iPhone15PM\n(实测RGGB)",
        "Mate20Pro": "Mate20Pro\n(报道实测)",
        "Canon_R5": "Canon R5\n(实测RGGB)",
    }
    sensor_order = list(sensors_main.keys())
    illum_names = list(ds["lights"].keys())

    # -------------------------------------------------------------------------
    # 实验 1：传感器通道光谱形状体检
    # -------------------------------------------------------------------------
    print("\n[实验 1] 传感器通道几何体检 (380-730 nm, 5 nm 步长):")
    exp1_rows = []
    for skey in sensor_order:
        S = sensors_main[skey]
        r, m, b = S[:, 0], S[:, 1], S[:, 2]
        cos_rm = float(np.dot(r, m) / (np.linalg.norm(r) * np.linalg.norm(m)))
        cos_mb = float(np.dot(m, b) / (np.linalg.norm(m) * np.linalg.norm(b)))
        cond_shape = float(np.linalg.cond(S / np.linalg.norm(S, axis=0, keepdims=True)))
        m_peak = float(wl_main[np.argmax(m)])
        red_mask = (wl_main >= 600) & (wl_main <= 640)
        red_ratio = float(np.mean(m[red_mask]) / np.max(m))
        exp1_rows.append((skey, m_peak, red_ratio, cos_rm, cos_mb, cond_shape))
        print(
            f"  - {skey:<18s} | M峰={m_peak:3.0f}nm | 600-640红区/峰={red_ratio*100:4.1f}% "
            f"| cos(R,M)={cos_rm:.3f} | cos(M,B)={cos_mb:.3f} | 形状条件数={cond_shape:.2f}"
        )

    # -------------------------------------------------------------------------
    # 实验 2：12 种光源临界光谱全景扫描（214 全量 + 209 剔除>1 复核 + 阈值扫描 + +35%进光假设敏感性）
    # -------------------------------------------------------------------------
    print("\n[实验 2] 12 种 CIE 光源临界配对统计 (等白板总电子数 12000e-, 4x4阵元马氏距离):")
    heat_pairs = np.zeros((len(illum_names), len(sensor_order)), dtype=int)
    res_grid: Dict[str, Dict[str, CriticalResult]] = {}
    res_clean209: Dict[str, Dict[str, int]] = {}
    res_plus35: Dict[str, int] = {}

    for r_idx, iname in enumerate(illum_names):
        spd = ds["lights"][iname]
        res_grid[iname] = {}
        res_clean209[iname] = {}
        for c_idx, skey in enumerate(sensor_order):
            res = analyze_critical_spectra(ds["R_all"], spd, ds["cmf"], sensors_main[skey], ds["d_wl"], mode="mahalanobis")
            res_grid[iname][skey] = res
            heat_pairs[r_idx, c_idx] = res.n_pairs
            # 剔除 train190 中 >1 的 5 列（209色稳健性复核）
            res_c = analyze_critical_spectra(ds["R_all"][ds["clean_mask"]], spd, ds["cmf"], sensors_main[skey], ds["d_wl"], mode="mahalanobis")
            res_clean209[iname][skey] = res_c.n_pairs

        # 情景敏感性：假设 Ctrl_RYYB 额外多收光 +35%
        res_p35 = analyze_critical_spectra(
            ds["R_all"], spd, ds["cmf"], sensors_main["Ctrl_RYYB"], ds["d_wl"],
            mode="mahalanobis", extra_gain_mult=1.35
        )
        res_plus35[iname] = res_p35.n_pairs

        g0 = res_grid[iname]["fig14_RGGB"]
        c0 = res_grid[iname]["Ctrl_RYYB"]
        y0 = res_grid[iname]["fig14_RYYB"]
        ip = res_grid[iname]["iPhone_15_Pro_Max"]
        print(
            f"  * {iname:<9s} | fig14_RGGB={g0.n_pairs:3d}对({g0.pct_crit_samples:4.1f}%) "
            f"| Ctrl_RYYB={c0.n_pairs:3d}对({c0.pct_crit_samples:4.1f}%, +35%光={res_p35.n_pairs:3d}对) "
            f"| fig14_RYYB={y0.n_pairs:3d}对 | iPhone15PM={ip.n_pairs:3d}对"
        )

    # 阈值扫描（白平衡欧氏距离）
    sweep_phi = np.array([0.003, 0.005, 0.008, 0.010, 0.012, 0.015, 0.018, 0.020])
    sweep_results: Dict[str, Dict[str, np.ndarray]] = {}
    for iname in ("D65", "A", "LED-RGB1"):
        sweep_results[iname] = {}
        for skey in ("fig14_RGGB", "Ctrl_RYYB", "fig14_RYYB"):
            cnts = [
                analyze_critical_spectra(ds["R_all"], ds["lights"][iname], ds["cmf"], sensors_main[skey], ds["d_wl"],
                                         mode="wb_euclidean", phi_c_wb=float(pc)).n_pairs
                for pc in sweep_phi
            ]
            sweep_results[iname][skey] = np.array(cnts)

    # 400-700nm (10nm 原生点) 跨全部 10 款实测/报道实测 RGGB + P30Pro_est 复核
    wl_400 = np.arange(400.0, 705.0, 10.0)
    ds400 = load_all_dataset_on_grid(wl_400)
    check_400_ids = [
        "Canon_5D_II", "Canon_5D_III", "Canon_5D_IV", "Canon_R5",
        "Mate20Pro", "iPhone_XS_Max", "iPhone_15_Pro_Max", "iPhone_11", "iPhone_12_Pro_Max", "P30Pro_est"
    ]
    print("\n[实验 2 附录] 400-700nm (10nm原生网格) 跨真机 RGGB 池复核 (A 钨丝灯 / LED-RGB1):")
    cross400_rows = []
    for label, S_mat in [("fig14_RGGB", ds400["fig14_rggb"]), ("Ctrl_RYYB", ds400["ctrl_ryyb"]), ("fig14_RYYB", ds400["fig14_ryyb"])] + [
        (cid, ds400["cam_pool"][cid]) for cid in check_400_ids
    ]:
        na = analyze_critical_spectra(ds400["R_all"], ds400["lights"]["A"], ds400["cmf"], S_mat, ds400["d_wl"]).n_pairs
        nrgb = analyze_critical_spectra(ds400["R_all"], ds400["lights"]["LED-RGB1"], ds400["cmf"], S_mat, ds400["d_wl"]).n_pairs
        nd65 = analyze_critical_spectra(ds400["R_all"], ds400["lights"]["D65"], ds400["cmf"], S_mat, ds400["d_wl"]).n_pairs
        cross400_rows.append((label, nd65, na, nrgb))
        print(f"  - {label:<18s} | D65={nd65:3d}对 | A钨丝={na:3d}对 | LED-RGB1={nrgb:3d}对")

    # -------------------------------------------------------------------------
    # 实验 3：3×3 CCM 拟合 (train190 -> test24) 与临界表 Z 联动诊断
    # -------------------------------------------------------------------------
    print("\n[实验 3] 3×3 CCM 独立测试色差 (train190 拟合 -> test24 ColorChecker 评估):")
    ccm_by_illum: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for iname in ("D65", "A", "LED-B3", "LED-RGB1"):
        ccm_by_illum[iname] = {}
        print(f"  光源 {iname}:")
        for skey in ("fig14_RGGB", "Ctrl_RYYB", "fig14_RYYB", "Sanity_Linear", "iPhone_15_Pro_Max", "Canon_R5"):
            out = fit_and_eval_ccm(ds["R_tr"], ds["R_24"], ds["lights"][iname], ds["cmf"], sensors_main[skey], ds["d_wl"])
            ccm_by_illum[iname][skey] = out
            print(
                f"    {skey:<18s} | ΔE*ab 均值={np.mean(out['test_de_ab']):4.2f}, P95={np.percentile(out['test_de_ab'],95):4.2f} "
                f"| ΔE00 均值={np.mean(out['test_de00']):4.2f}, P95={np.percentile(out['test_de00'],95):4.2f}, Max={np.max(out['test_de00']):4.2f} ({ds['t24_names'][int(np.argmax(out['test_de00']))]})"
            )

    # -------------------------------------------------------------------------
    # 实验 4：挖出 A 钨丝灯下（翻车最突出）仅因 G->Y 沦为脸盲的 Top-5 真实色块对
    # -------------------------------------------------------------------------
    focus_illum = "A"
    res_a_rggb = res_grid[focus_illum]["fig14_RGGB"]
    res_a_ctrl = res_grid[focus_illum]["Ctrl_RYYB"]
    res_a_ip15 = res_grid[focus_illum]["iPhone_15_Pro_Max"]

    top_cases = []
    if res_a_ctrl.n_pairs > 0:
        dm_rggb = eval_pair_mahal(res_a_rggb, res_a_ctrl.pair_i, res_a_ctrl.pair_j)
        dm_ip15 = eval_pair_mahal(res_a_ip15, res_a_ctrl.pair_i, res_a_ctrl.pair_j)
        # 筛选：Ctrl_RYYB 脸盲 (已满足 <=2.448)，但 fig14_RGGB 与实测 iPhone15PM 均明显分得清 (>3.5)
        cand = np.where((dm_rggb >= 3.5) & (dm_ip15 >= 3.5))[0]
        if len(cand) < 5:
            cand = np.where(dm_rggb >= 2.8)[0]
        score = res_a_ctrl.pair_duv[cand] * np.minimum(dm_rggb[cand], 12.0) / (res_a_ctrl.pair_dist[cand] + 0.3)
        order = cand[np.argsort(score)[::-1]]

        used_samples = set()
        for k in order:
            ii, jj = int(res_a_ctrl.pair_i[k]), int(res_a_ctrl.pair_j[k])
            if ii in used_samples or jj in used_samples:
                continue
            used_samples.add(ii)
            used_samples.add(jj)
            top_cases.append((ii, jj, float(res_a_ctrl.pair_duv[k]), float(dm_rggb[k]), float(res_a_ctrl.pair_dist[k]), float(dm_ip15[k])))
            if len(top_cases) >= 5:
                break

    print(f"\n[实验 4] Top-{len(top_cases)} 真实色块对（{focus_illum} 钨丝灯：仅换 G->Y 即脸盲，RGGB 与 iPhone15PM 均可分辨）:")
    for idx_c, (ii, jj, duv, dmg, dmc, dmi) in enumerate(top_cases, 1):
        ni = CC24_CN_NAMES.get(ds["all_names"][ii], ds["all_names"][ii])
        nj = CC24_CN_NAMES.get(ds["all_names"][jj], ds["all_names"][jj])
        print(
            f"  案例{idx_c}: {ni}(h={res_a_ctrl.hue[ii]:.0f}°) vs {nj}(h={res_a_ctrl.hue[jj]:.0f}°)"
            f" | 人眼Δu'v'={duv:.4f} (≈{duv/0.0011:.0f}步) | Ctrl_RYYB d_M={dmc:.2f} vs RGGB d_M={dmg:.2f} / iP15 d_M={dmi:.2f}"
        )

    # -------------------------------------------------------------------------
    # 生成全部 4 张图表
    # -------------------------------------------------------------------------
    plot_fig1_real_ssf_and_lights(ds, sensors_main, os.path.join(OUTPUT_DIR, "fig1_real_ssf_and_lights.png"))
    plot_fig2_heatmap_and_sweeps(
        illum_names, sensor_order, sensor_labels, heat_pairs, sweep_phi, sweep_results,
        os.path.join(OUTPUT_DIR, "fig2_12lights_heatmap_and_sweep.png"),
    )
    plot_fig3_ccm_vs_critical(
        ds["t24_names"], ccm_by_illum["D65"], ccm_by_illum["A"], res_a_ctrl, res_a_rggb,
        os.path.join(OUTPUT_DIR, "fig3_ccm_vs_critical_diagnosis.png"),
    )
    plot_fig4_real_top_cases(
        wl_main, ds["R_all"], ds["all_names"], ds["lights"][focus_illum], ds["cmf"], ds["d_wl"],
        res_a_rggb, res_a_ctrl, top_cases, "A 钨丝灯 2856K",
        os.path.join(OUTPUT_DIR, "fig4_real_top_confusion_cases.png"),
    )

    # -------------------------------------------------------------------------
    # 输出完整 Markdown 报告
    # -------------------------------------------------------------------------
    md = [
        "# 基于 `D:\\RYYB\\dataset` 真实数据的 RYYB vs. RGGB 实验报告",
        "",
        "> **数据与证据边界声明**：",
        "> - CIE 1931 2° CMF、12 种 CIE 标准/LED 光源、214 条色卡（`train190 + test24`）与真机 RGGB 基准池均为公开实测/标准数据；",
        "> - `ssf_fig14.csv` 为刊物图 14 估读，**绝对 QE 尺度未知**，因此马氏距离实验采用“等白板总电子数 (12,000 e⁻/阵元, 4×4 阵元)”假设，严格比较光谱形状与条件数，不推算量产通光量。",
        "",
        "## 实验 1：传感器通道光谱形状体检 (380–730 nm)",
        "",
        "| 传感器 | 中间通道峰 | 600–640nm 红区/峰 | cos(R, M) | cos(M, B) | 形状条件数 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for skey, mp, rr, crm, cmb, cs in exp1_rows:
        md.append(f"| {skey} | {mp:.0f} nm | {rr*100:.1f}% | {crm:.3f} | {cmb:.3f} | {cs:.2f} |")

    md += [
        "",
        "## 实验 2：12 种 CIE 光源临界光谱配对全景（含 209 色稳健性复核与 +35% 进光假设情景）",
        "",
        "| 光源 | fig14_RGGB (214色 / 209色) | Ctrl_RYYB 仅换G→Y (214色 / 209色) | Ctrl_RYYB (假设+35%进光) | fig14_RYYB 原图 | Sanity_Linear 线性自检 | iPhone 15 PM | Canon R5 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for iname in illum_names:
        md.append(
            f"| {iname} "
            f"| {res_grid[iname]['fig14_RGGB'].n_pairs} / {res_clean209[iname]['fig14_RGGB']} "
            f"| **{res_grid[iname]['Ctrl_RYYB'].n_pairs}** / {res_clean209[iname]['Ctrl_RYYB']} "
            f"| {res_plus35[iname]} "
            f"| {res_grid[iname]['fig14_RYYB'].n_pairs} "
            f"| {res_grid[iname]['Sanity_Linear'].n_pairs} "
            f"| {res_grid[iname]['iPhone_15_Pro_Max'].n_pairs} "
            f"| {res_grid[iname]['Canon_R5'].n_pairs} |"
        )

    md += [
        "",
        "### 400–700 nm (10 nm 原生点) 跨 10 款真机 RGGB 池复核",
        "",
        "| 传感器 | D65 临界对 | A 钨丝灯临界对 | LED-RGB1 临界对 |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for lbl, nd, na, nrgb in cross400_rows:
        md.append(f"| {lbl} | {nd} | {na} | {nrgb} |")

    md += [
        "",
        "## 实验 3：3×3 CCM 独立测试色差（`train190` 拟合 → `test24` ColorChecker 评估）",
        "",
        "| 光源 | 传感器 | ΔE*ab 均值 / P95 | ΔE00 均值 / P95 | 最差色块 (ΔE00) |",
        "| :--- | :--- | :---: | :---: | :--- |",
    ]
    for iname in ("D65", "A", "LED-B3", "LED-RGB1"):
        for skey in ("fig14_RGGB", "Ctrl_RYYB", "fig14_RYYB", "Sanity_Linear", "iPhone_15_Pro_Max", "Canon_R5"):
            o = ccm_by_illum[iname][skey]
            wi = int(np.argmax(o["test_de00"]))
            md.append(
                f"| {iname} | {skey} | {np.mean(o['test_de_ab']):.2f} / {np.percentile(o['test_de_ab'],95):.2f} "
                f"| {np.mean(o['test_de00']):.2f} / {np.percentile(o['test_de00'],95):.2f} "
                f"| {CC24_CN_NAMES[ds['t24_names'][wi]]} ({o['test_de00'][wi]:.2f}) |"
            )

    md += [
        "",
        f"## 实验 4：Top-{len(top_cases)} 真实色块临界混淆案例（A 钨丝灯：仅换 G→Y 即脸盲）",
        "",
        "| 案例 | 色块 1 (色相) | 色块 2 (色相) | 人眼 Δu'v' (MacAdam步) | Ctrl_RYYB d_M | fig14_RGGB d_M | iPhone15PM d_M |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for idx_c, (ii, jj, duv, dmg, dmc, dmi) in enumerate(top_cases, 1):
        ni = CC24_CN_NAMES.get(ds["all_names"][ii], ds["all_names"][ii])
        nj = CC24_CN_NAMES.get(ds["all_names"][jj], ds["all_names"][jj])
        md.append(
            f"| {idx_c} | {ni} ({res_a_ctrl.hue[ii]:.0f}°) | {nj} ({res_a_ctrl.hue[jj]:.0f}°) "
            f"| {duv:.4f} (≈{duv/0.0011:.0f}步) | **{dmc:.2f}** | {dmg:.2f} | {dmi:.2f} |"
        )

    md += [
        "",
        "## 生成图表清单",
        "- `fig1_real_ssf_and_lights.png`",
        "- `fig2_12lights_heatmap_and_sweep.png`",
        "- `fig3_ccm_vs_critical_diagnosis.png`",
        "- `fig4_real_top_confusion_cases.png`",
    ]
    report_path = os.path.join(OUTPUT_DIR, "real_dataset_report.md")
    with open(report_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(md))

    print("\n" + "=" * 78)
    print(f"全部实验图表与报告已输出至: {OUTPUT_DIR}")
    print("=" * 78)


if __name__ == "__main__":
    main()
