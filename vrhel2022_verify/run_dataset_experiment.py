"""基于 D:\RYYB\dataset 全新数据重新复现并验证 Vrhel & Trussell (2022)

严格遵守 D:\RYYB\dataset\README.md 与 camera_ssf\README.md 的数据规范：
- 共同精确网格：400–700 nm，步长 10 nm（N = 31，仅抽原始网格点，不做额外平滑）
- 24 组相机 SSF：
  - camera_ssf/spectra.csv 中的 22 台相机（11 台 measured/reported_measured + 11 台 estimated）
  - ssf_fig14.csv 中的 Fig14_RGGB 与 Fig14_RYYB（在散点图中高亮标注）
  - 因不同来源绝对尺度不可比较，各相机统一按对应光源下白板最大通道读数 = 2500 DN 标定曝光
- 反射光谱集：
  - test24.csv（BabelColor 24 色平均谱）
  - train190.csv（ASWF 190 色；同时提供剔除 README 提及的 5 列超 1.0 峰值的复算对照）
  - train190 + 5% 极暗样本（L* < 15）与剔除暗样本对照（验证论文核心暗部失真机制）
- 光源对比（lights.csv）：
  - 等能白光 E（论文原设定）、CIE D65、CIE A、CIE LED-B1
"""

from pathlib import Path
import csv
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DATASET_DIR = Path(r"D:\RYYB\dataset")
RES_DIR = Path(__file__).parent / "results_new_dataset"
RES_DIR.mkdir(parents=True, exist_ok=True)

WL = np.arange(400.0, 701.0, 10.0)  # 400..700 nm, 10 nm step (N=31)

# 复用已验证通过的核心数学函数
from run_verification import (
    xyz_to_lab,
    verify_jacobian_and_kronecker,
    compute_vora_value,
    precompute_spectral_terms,
    compute_sharma_and_sd_foms,
    simulate_mean_delta_e,
)


# ==============================================================================
# 1. 解析 D:\RYYB\dataset 下的全部 CSV（严格取 400..700nm 每 10nm 原始点）
# ==============================================================================
def load_csv_on_grid(path: Path, wl_grid: np.ndarray):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = {}
        for row in reader:
            if not row:
                continue
            nm = round(float(row[0]), 4)
            rows[nm] = [float(x) for x in row[1:]]
    data = np.array([rows[float(w)] for w in wl_grid], dtype=float)
    return header[1:], data


def load_all_new_datasets():
    # 1. CIE 1931 2° CMF (cmf.csv)
    _, A_raw = load_csv_on_grid(DATASET_DIR / "cmf.csv", WL)  # (31, 3)

    # 2. 光源 SPD (lights.csv)
    light_names, lights_mat = load_csv_on_grid(DATASET_DIR / "lights.csv", WL)
    lights = {name: lights_mat[:, i] for i, name in enumerate(light_names)}
    lights["E"] = np.ones(len(WL), dtype=float)  # 等能白光

    # 3. 反射谱：test24.csv 与 train190.csv
    test24_names, R_test24 = load_csv_on_grid(DATASET_DIR / "test24.csv", WL)  # (31, 24)
    train190_names, R_train190 = load_csv_on_grid(DATASET_DIR / "train190.csv", WL)  # (31, 190)

    # README 提及：patch85, 89, 114, 125, 128 在部分波长 > 1.0，提供剔除这 5 列的纯净版
    over1_cols = [i for i in range(R_train190.shape[1]) if np.max(R_train190[:, i]) > 1.0]
    keep_le1 = [i for i in range(R_train190.shape[1]) if i not in over1_cols]
    R_train185 = R_train190[:, keep_le1]

    # 4. 22 台相机 SSF (camera_ssf/sources.csv + spectra.csv)
    evidence_map = {}
    source_map = {}
    with open(DATASET_DIR / "camera_ssf" / "sources.csv", "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            evidence_map[row["id"]] = row["evidence"]
            source_map[row["id"]] = row["source"]

    cam_rows = {}
    with open(DATASET_DIR / "camera_ssf" / "spectra.csv", "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cid = row["id"]
            nm = round(float(row["nm"]), 4)
            cam_rows.setdefault(cid, {})[nm] = [float(row["R"]), float(row["middle"]), float(row["B"])]

    cam_ids = []
    cam_evidences = []
    cam_arrays = []
    for cid, wl_map in cam_rows.items():
        arr = np.array([wl_map[float(w)] for w in WL], dtype=float)
        arr = np.maximum(arr, 0.0)
        cam_ids.append(cid)
        cam_evidences.append(evidence_map.get(cid, "unknown"))
        cam_arrays.append(arr)

    # 5. 加入 ssf_fig14.csv 中的 RGGB 与 RYYB（图像估读曲线）
    fig14_cols, fig14_mat = load_csv_on_grid(DATASET_DIR / "ssf_fig14.csv", WL)
    # columns: RGGB_R, RGGB_G, RGGB_B, RYYB_R, RYYB_Y, RYYB_B
    cam_ids.extend(["Fig14_RGGB", "Fig14_RYYB"])
    cam_evidences.extend(["fig14_digitized", "fig14_digitized"])
    cam_arrays.append(np.maximum(fig14_mat[:, 0:3], 0.0))
    cam_arrays.append(np.maximum(fig14_mat[:, 3:6], 0.0))

    G_all = np.stack(cam_arrays, axis=0)  # (24, 31, 3)

    print(f"[数据加载完成] 相机数={len(cam_ids)} (含 22 台 camera_ssf + Fig14_RGGB/RYYB)")
    print(f"  证据分层统计: measured={cam_evidences.count('measured')}, "
          f"reported_measured={cam_evidences.count('reported_measured')}, "
          f"estimated={cam_evidences.count('estimated')}, fig14={cam_evidences.count('fig14_digitized')}")
    print(f"  色卡光谱: test24={R_test24.shape}, train190={R_train190.shape} "
          f"(超1.0列索引+1={[i+1 for i in over1_cols]}, 剔除后 train185={R_train185.shape})")
    print(f"  可用光源 ({len(lights)}): {list(lights.keys())}")
    return {
        "A_raw": A_raw,
        "lights": lights,
        "R_test24": R_test24,
        "R_train190": R_train190,
        "R_train185": R_train185,
        "G_all": G_all,
        "cam_ids": cam_ids,
        "cam_evidences": cam_evidences,
    }


# ==============================================================================
# 2. 在给定光源与反射率集下评估全部相机
# ==============================================================================
def run_one_condition(
    label: str,
    A_raw: np.ndarray,
    illum_spd: np.ndarray,
    G_raw_all: np.ndarray,
    cam_ids: list,
    cam_evidences: list,
    R_refl: np.ndarray,
    white_dn: float = 2500.0,
    gamma: float = 0.8,
    n_trials: int = 1000,
):
    """注意辐射光谱 r = diag(L) * refl；白点为完美漫反射体在光源 L 下的 XYZ"""
    t0 = time.time()
    # 辐射光谱矩阵 R_rad = illum[:, None] * R_refl -> (31, P)
    R_rad = illum_spd[:, None] * R_refl
    white_rad = illum_spd.copy()

    # 归一化 A，使光源白点 Y_n = 1.0
    white_raw = A_raw.T @ white_rad
    A = A_raw / white_raw[1]
    white_xyz = A.T @ white_rad  # [Xn, 1.0, Zn]

    # 归一化各相机：令完美白板在当前光源下最大通道读数 = white_dn
    n_cams = G_raw_all.shape[0]
    G_scaled = np.zeros_like(G_raw_all)
    for i in range(n_cams):
        w_resp = G_raw_all[i].T @ white_rad
        G_scaled[i] = G_raw_all[i] * (white_dn / np.max(w_resp))

    precomp = precompute_spectral_terms(A, R_rad, white_xyz)

    vora = np.zeros(n_cams)
    sharma_raw = np.zeros(n_cams)
    sharma_adj = np.zeros(n_cams)
    sd_raw = np.zeros(n_cams)
    sd_adj = np.zeros(n_cams)
    dE_avg = np.zeros(n_cams)

    for idx in range(n_cams):
        G = G_scaled[idx]
        # 按论文 Eq.(6) 计算针对当前相机响应（可记含光源或纯灵敏度，此处按标准 Vora(A, G)）
        vora[idx] = compute_vora_value(A, G)
        sr, sa, sdr, sda = compute_sharma_and_sd_foms(G, R_rad, gamma, precomp)
        sharma_raw[idx] = sr
        sharma_adj[idx] = sa
        sd_raw[idx] = sdr
        sd_adj[idx] = sda
        dE_avg[idx] = simulate_mean_delta_e(A, G, R_rad, white_xyz, gamma, n_trials=n_trials, seed=2026 + idx)

    def corr(x, y, mask=None):
        if mask is not None:
            x, y = x[mask], y[mask]
        return float(np.corrcoef(x, y)[0, 1])

    meas_mask = np.array([ev in ("measured", "reported_measured") for ev in cam_evidences])
    lab_true = xyz_to_lab(precomp["T_true"], white_xyz)
    n_dark = int(np.sum(lab_true[:, 0] < 15.0))

    res = {
        "label": label,
        "P": R_refl.shape[1],
        "n_dark": n_dark,
        "vora": vora,
        "sharma_raw": sharma_raw,
        "sharma_adj": sharma_adj,
        "sd_raw": sd_raw,
        "sd_adj": sd_adj,
        "dE_avg": dE_avg,
        "r_vora": corr(vora, dE_avg),
        "r_sharma_raw": corr(sharma_raw, dE_avg),
        "r_sharma_adj": corr(sharma_adj, dE_avg),
        "r_sd_adj": corr(sd_adj, dE_avg),
        "r_sharma_adj_meas": corr(sharma_adj, dE_avg, meas_mask),
        "r_sd_adj_meas": corr(sd_adj, dE_avg, meas_mask),
        "lab_true": lab_true,
        "cam_ids": cam_ids,
        "cam_evidences": cam_evidences,
    }
    print(
        f"[{label:26s}] P={R_refl.shape[1]:3d} (暗L*<15:{n_dark:2d}) {time.time()-t0:4.1f}s | "
        f"ΔE={dE_avg.min():.2f}~{dE_avg.max():.2f} | "
        f"r(Vora)={res['r_vora']:+.3f} | "
        f"r(老Sharma+√)={res['r_sharma_adj']:+.4f} (实测11台:{res['r_sharma_adj_meas']:+.4f}) | "
        f"r(新SD+√)={res['r_sd_adj']:+.4f} (实测11台:{res['r_sd_adj_meas']:+.4f})"
    )
    return res


def scatter_highlight(ax, x, y, cam_ids, cam_evidences, title, xlabel, color_main="#1f77b4", xlim=None, ylim=None):
    # 区分实测相机、预测相机，以及高亮 Fig14_RGGB 和 Fig14_RYYB
    for i, (cid, ev) in enumerate(zip(cam_ids, cam_evidences)):
        if cid == "Fig14_RGGB":
            ax.scatter(x[i], y[i], s=130, marker="*", color="#0066cc", edgecolors="black", linewidths=0.8, zorder=6, label="Fig14_RGGB")
        elif cid == "Fig14_RYYB":
            ax.scatter(x[i], y[i], s=140, marker="*", color="#ff9900", edgecolors="black", linewidths=0.8, zorder=6, label="Fig14_RYYB")
        elif ev in ("measured", "reported_measured"):
            ax.scatter(x[i], y[i], s=42, facecolors=color_main, edgecolors="black", linewidths=0.6, alpha=0.85, zorder=4)
        else:
            ax.scatter(x[i], y[i], s=38, facecolors="none", edgecolors=color_main, linewidths=1.3, zorder=3)

    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, slope * xs + intercept, "r--", linewidth=1.2, zorder=2)
    r = float(np.corrcoef(x, y)[0, 1])
    ax.set_title(f"{title}\n全部24台 r = {r:.4f}", fontsize=10.2, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9.2)
    ax.set_ylabel("平均 ΔE (CIE76)", fontsize=9.2)
    ax.grid(True, linestyle=":", alpha=0.5)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)


def inject_dark_samples(A_raw, illum_spd, R_refl, frac=0.05, seed=2026):
    """在反射光谱集中随机压暗 frac 比例样本至 L* ∈ [3, 14]（Y/Yn ∈ [0.003, 0.017]）"""
    rng = np.random.default_rng(seed)
    white_raw = A_raw.T @ illum_spd
    A = A_raw / white_raw[1]
    P = R_refl.shape[1]
    n_dark = max(1, int(round(frac * P)))
    idx = rng.choice(P, size=n_dark, replace=False)
    R_out = R_refl.copy()
    orig_Y = A[:, 1] @ (illum_spd[:, None] * R_refl[:, idx])
    target_Y = rng.uniform(0.003, 0.017, size=n_dark)
    scales = target_Y / np.maximum(orig_Y, 1e-6)
    R_out[:, idx] = R_refl[:, idx] * scales[None, :]
    return R_out, idx


def main():
    d = load_all_new_datasets()
    A_raw = d["A_raw"]
    lights = d["lights"]
    G_all = d["G_all"]
    cam_ids = d["cam_ids"]
    cam_evidences = d["cam_evidences"]
    R_test24 = d["R_test24"]
    R_train190 = d["R_train190"]
    R_train185 = d["R_train185"]

    # 自检
    A_check = A_raw / (A_raw[:, 1].sum())
    verify_jacobian_and_kronecker(A_check, A_check.T @ np.ones(len(WL)))

    WHITE_DN = 2500.0
    GAMMA = 0.8
    N_TRIALS = 1000

    # 先检查原始 train190 和 test24 在 D65 / E 下本身有多少 L* < 15 暗块！
    for lname in ("E", "D65"):
        w = A_raw.T @ lights[lname]
        A_n = A_raw / w[1]
        w_n = A_n.T @ lights[lname]
        for rname, R in [("test24", R_test24), ("train190", R_train190), ("train185(<=1)", R_train185)]:
            lab = xyz_to_lab((A_n.T @ (lights[lname][:, None] * R)).T, w_n)
            print(f"  [色域统计 {lname:3s} | {rname:13s}] L* 范围=[{lab[:,0].min():.2f}, {lab[:,0].max():.2f}], "
                  f"L*<15 数量={int(np.sum(lab[:,0]<15.0))}/{R.shape[1]}")

    # 构造对照集：
    # 1) 原始 train190（自带少量真实暗块或检查是否有）
    # 2) train190 + 额外掺入 5% 极暗样本 (L* < 15)
    # 3) 从 train190+5%暗块 中剔除所有 L* < 15 样本
    R_train190_dark_E, _ = inject_dark_samples(A_raw, lights["E"], R_train190, frac=0.05, seed=2022)
    R_train190_dark_D65, _ = inject_dark_samples(A_raw, lights["D65"], R_train190, frac=0.05, seed=2022)

    def remove_dark(illum_spd, R):
        w = A_raw.T @ illum_spd
        A_n = A_raw / w[1]
        w_n = A_n.T @ illum_spd
        lab = xyz_to_lab((A_n.T @ (illum_spd[:, None] * R)).T, w_n)
        return R[:, lab[:, 0] >= 15.0]

    R_train190_nodark_E = remove_dark(lights["E"], R_train190_dark_E)
    R_train190_nodark_D65 = remove_dark(lights["D65"], R_train190_dark_D65)

    print("\n================ 实验 A：等能白光 E（严格对齐 Vrhel 2022 设定） ================")
    res_E_24 = run_one_condition("E | test24 (24色)", A_raw, lights["E"], G_all, cam_ids, cam_evidences, R_test24, WHITE_DN, GAMMA, N_TRIALS)
    res_E_190 = run_one_condition("E | train190 (原表)", A_raw, lights["E"], G_all, cam_ids, cam_evidences, R_train190, WHITE_DN, GAMMA, N_TRIALS)
    res_E_185 = run_one_condition("E | train185 (剔除>1)", A_raw, lights["E"], G_all, cam_ids, cam_evidences, R_train185, WHITE_DN, GAMMA, N_TRIALS)
    res_E_dark = run_one_condition("E | train190+5%暗块", A_raw, lights["E"], G_all, cam_ids, cam_evidences, R_train190_dark_E, WHITE_DN, GAMMA, N_TRIALS)
    res_E_rem = run_one_condition("E | 剔除全部L*<15后", A_raw, lights["E"], G_all, cam_ids, cam_evidences, R_train190_nodark_E, WHITE_DN, GAMMA, N_TRIALS)

    print("\n================ 实验 B：真实 CIE 光源对比（D65 / A / LED-B1，基于 train190） ================")
    res_D65_190 = run_one_condition("D65 | train190 (原表)", A_raw, lights["D65"], G_all, cam_ids, cam_evidences, R_train190, WHITE_DN, GAMMA, N_TRIALS)
    res_D65_dark = run_one_condition("D65 | train190+5%暗块", A_raw, lights["D65"], G_all, cam_ids, cam_evidences, R_train190_dark_D65, WHITE_DN, GAMMA, N_TRIALS)
    res_D65_rem = run_one_condition("D65 | 剔除全部L*<15后", A_raw, lights["D65"], G_all, cam_ids, cam_evidences, R_train190_nodark_D65, WHITE_DN, GAMMA, N_TRIALS)
    res_A_190 = run_one_condition("A(暖光) | train190", A_raw, lights["A"], G_all, cam_ids, cam_evidences, R_train190, WHITE_DN, GAMMA, N_TRIALS)
    res_LED_190 = run_one_condition("LED-B1 | train190", A_raw, lights["LED-B1"], G_all, cam_ids, cam_evidences, R_train190, WHITE_DN, GAMMA, N_TRIALS)

    # ==========================================================================
    # 图 1：Vora 值 vs 真实 ΔE（标出 Fig14_RGGB / Fig14_RYYB）
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for ax, res in zip(axes, [res_E_24, res_E_190, res_D65_190]):
        scatter_highlight(ax, res["vora"], res["dE_avg"], cam_ids, cam_evidences, res["label"], "Vora 值", color_main="#1f77b4")
    axes[0].legend(loc="best", fontsize=8.5)
    fig.suptitle("新数据集实验 1：24 台相机（含手机/佳能/RGGB/RYYB）Vora 值 vs 真实平均 ΔE", fontsize=12.8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RES_DIR / "new_fig1_vora_vs_dE.png", dpi=180)
    plt.close(fig)

    # ==========================================================================
    # 图 2：核心大对照（D65 下 train190 原表 vs +5%暗块 vs 剔除L*<15）
    # ==========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2))
    tri_d65 = [res_D65_190, res_D65_dark, res_D65_rem]
    x_min_old = min(r["sharma_adj"].min() for r in tri_d65) - 0.015
    x_max_old = max(r["sharma_adj"].max() for r in tri_d65) + 0.015
    x_min_new = min(r["sd_adj"].min() for r in tri_d65) - 0.015
    x_max_new = max(r["sd_adj"].max() for r in tri_d65) + 0.015
    y_min = min(r["dE_avg"].min() for r in tri_d65) - 0.25
    y_max = max(r["dE_avg"].max() for r in tri_d65) + 0.25

    for col, res in enumerate(tri_d65):
        scatter_highlight(
            axes[0, col], res["sharma_adj"], res["dE_avg"], cam_ids, cam_evidences,
            f"传统 Sharma FOM (+根号)\n{res['label']} (暗块={res['n_dark']})",
            "传统线性化 Sharma FOM", color_main="#d62728", xlim=(x_min_old, x_max_old), ylim=(y_min, y_max)
        )
        scatter_highlight(
            axes[1, col], res["sd_adj"], res["dE_avg"], cam_ids, cam_evidences,
            f"信号相关噪声 FOM (+根号)\n{res['label']} (暗块={res['n_dark']})",
            "信号相关噪声线性化 FOM", color_main="#2ca02c", xlim=(x_min_new, x_max_new), ylim=(y_min, y_max)
        )
    axes[0, 0].legend(loc="best", fontsize=8.5)
    axes[1, 0].legend(loc="best", fontsize=8.5)
    fig.suptitle(
        "新数据集实验 2（CIE D65 + ASWF train190）：传统 Sharma FOM vs 信号相关 FOM（实心=实测，空心=预测，星标=RGGB/RYYB）",
        fontsize=12.5, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(RES_DIR / "new_fig2_d65_sharma_vs_sd.png", dpi=180)
    plt.close(fig)

    # ==========================================================================
    # 图 3：多光源对比（E / D65 / A / LED-B1，新 FOM vs 老 FOM）
    # ==========================================================================
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.6))
    multi_res = [res_E_190, res_D65_190, res_A_190, res_LED_190]
    for col, res in enumerate(multi_res):
        scatter_highlight(
            axes[0, col], res["sharma_adj"], res["dE_avg"], cam_ids, cam_evidences,
            f"老 Sharma(+根号)\n{res['label']}", "老 Sharma FOM", color_main="#d62728"
        )
        scatter_highlight(
            axes[1, col], res["sd_adj"], res["dE_avg"], cam_ids, cam_evidences,
            f"新 信号相关(+根号)\n{res['label']}", "新 信号相关 FOM", color_main="#2ca02c"
        )
    axes[1, 0].legend(loc="best", fontsize=8)
    fig.suptitle("新数据集实验 3：跨四种光源（等能 E / 日光 D65 / 钨丝灯 A / LED-B1）在 train190 上的相关性对比", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RES_DIR / "new_fig3_multi_illuminants.png", dpi=180)
    plt.close(fig)

    # ==========================================================================
    # 图 4：排名错乱对比（D65 + train190 + 5%暗块）+ 逐相机结果表
    # ==========================================================================
    true_rank = np.argsort(np.argsort(res_D65_dark["dE_avg"])) + 1
    old_rank = np.argsort(np.argsort(-res_D65_dark["sharma_adj"])) + 1
    new_rank = np.argsort(np.argsort(-res_D65_dark["sd_adj"])) + 1
    mae_old = float(np.mean(np.abs(old_rank - true_rank)))
    mae_new = float(np.mean(np.abs(new_rank - true_rank)))
    max_old = int(np.max(np.abs(old_rank - true_rank)))
    max_new = int(np.max(np.abs(new_rank - true_rank)))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, pred_r, title_s, col, mae_v, max_v in [
        (axes[0], old_rank, "传统 Sharma FOM 预测排名", "#d62728", mae_old, max_old),
        (axes[1], new_rank, "信号相关噪声 FOM 预测排名", "#2ca02c", mae_new, max_new),
    ]:
        ax.scatter(true_rank, pred_r, s=46, color=col, alpha=0.85, zorder=3)
        for special_id, mk, mc in [("Fig14_RGGB", "*", "#0066cc"), ("Fig14_RYYB", "*", "#ff9900")]:
            si = cam_ids.index(special_id)
            ax.scatter(true_rank[si], pred_r[si], s=160, marker=mk, color=mc, edgecolors="black", zorder=5, label=special_id)
        ax.plot([1, len(cam_ids)], [1, len(cam_ids)], "k--", linewidth=1.2, alpha=0.6)
        ax.set_title(f"{title_s}\n平均错位 {mae_v:.2f} 位，最大错位 {max_v} 位", fontweight="bold")
        ax.set_xlabel("真实仿真 ΔE 排名（1=最准，24=最差）")
        ax.set_ylabel("FOM 预测排名（1=最高分）")
        ax.set_xlim(0, len(cam_ids) + 1)
        ax.set_ylim(0, len(cam_ids) + 1)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8.5)
    fig.suptitle("新数据集实验 4：24 台相机排名预测对比（D65 | train190 + 5%暗块）", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RES_DIR / "new_fig4_rank_comparison.png", dpi=180)
    plt.close(fig)

    # 输出逐相机详细对比表（按 D65 | train190 真实 ΔE 排序）
    order = np.argsort(res_D65_190["dE_avg"])
    summary_path = RES_DIR / "new_dataset_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Vrhel & Trussell (2022) 基于 D:\\RYYB\\dataset 全新数据实验汇总\n")
        f.write("=" * 95 + "\n")
        f.write(f"相机库: 24 组 (camera_ssf 22台 + Fig14_RGGB + Fig14_RYYB) | 白板基准={WHITE_DN} DN | gamma={GAMMA} | 仿真={N_TRIALS}次\n\n")
        f.write("一、各实验条件相关性汇总\n")
        for r in [res_E_24, res_E_190, res_E_185, res_E_dark, res_E_rem, res_D65_190, res_D65_dark, res_D65_rem, res_A_190, res_LED_190]:
            f.write(
                f"{r['label']:24s} | P={r['P']:3d} (暗:{r['n_dark']:2d}) | ΔE={r['dE_avg'].min():.2f}~{r['dE_avg'].max():.2f} | "
                f"r(Vora)={r['r_vora']:+.4f} | r(老Sharma+√)={r['r_sharma_adj']:+.4f} (实测11:{r['r_sharma_adj_meas']:+.4f}) | "
                f"r(新SD+√)={r['r_sd_adj']:+.4f} (实测11:{r['r_sd_adj_meas']:+.4f}) | "
                f"老范围=[{r['sharma_adj'].min():.3f},{r['sharma_adj'].max():.3f}] | "
                f"新范围=[{r['sd_adj'].min():.3f},{r['sd_adj'].max():.3f}]\n"
            )
        f.write(f"\n[D65 train190+5%暗块 排名错位] 老Sharma平均={mae_old:.2f}位(最大{max_old}位) | 新SD平均={mae_new:.2f}位(最大{max_new}位)\n\n")

        f.write("二、逐相机表现明细（D65 | train190 原表，按真实 ΔE 从优到劣排序）\n")
        f.write(f"{'排名':>4s} {'相机 ID':24s} {'证据层级':18s} {'Vora':>7s} {'老Sharma+√':>10s} {'新SD+√':>8s} {'D65 ΔE':>8s} {'A ΔE':>7s} {'LED ΔE':>7s}\n")
        for rk, i in enumerate(order, 1):
            f.write(
                f"{rk:4d} {cam_ids[i]:24s} {cam_evidences[i]:18s} "
                f"{res_D65_190['vora'][i]:7.4f} {res_D65_190['sharma_adj'][i]:10.4f} "
                f"{res_D65_190['sd_adj'][i]:8.4f} {res_D65_190['dE_avg'][i]:8.3f} "
                f"{res_A_190['dE_avg'][i]:7.3f} {res_LED_190['dE_avg'][i]:7.3f}\n"
            )

    print(f"\n[排名错位 D65 train190+5%暗块] 老Sharma平均={mae_old:.2f}位(最大{max_old}位) vs 新SD平均={mae_new:.2f}位(最大{max_new}位)")
    print(f"[全部完成] 结果已保存至: {RES_DIR}")


if __name__ == "__main__":
    main()
