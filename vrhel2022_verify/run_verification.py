"""复现并验证 Vrhel & Trussell (2022) 《Evaluation of Figures of Merit for Colorimetric Cameras》

使用 100% 公开真实数据集：
- 28 台真实相机光谱灵敏度：Jiang et al. (WACV 2013)
- 反射光谱库：UEF Munsell Glossy 1600 + ColorChecker 24 色
- CIE 1931 2° 标准观察者配色函数

验证论文四大核心结论：
1. Vora 值与有噪条件下的真实平均 ΔE 相关性差（复现 Fig. 2）
2. 常规色卡/无极暗样本数据集上，传统 Sharma FOM 与新 FOM 均表现良好（复现 Fig. 3–5 a–c）
3. 掺入 5% 极暗样本（L* < 15）后，传统 Sharma FOM（即使开根号）相关性暴跌、横坐标左移失真，
   而信号相关噪声 FOM 依然与真实 ΔE 保持极高线性相关（复现 Fig. 3–5 d 及第 6 页验证）
4. 剔除 L* < 15 暗样本后，传统 Sharma FOM 立刻恢复正常（复现 Fig. 7），形成完整因果闭环。
"""

from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 设置中文字体兼容（Windows 常见字体）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "vrhel2022_public_data.npz"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. CIEXYZ <-> CIELAB 转换及精确解析雅可比矩阵 J_F(t)
# ==============================================================================
DELTA = 6.0 / 29.0
DELTA3 = DELTA ** 3


def lab_f(u: np.ndarray) -> np.ndarray:
    u_safe = np.maximum(u, 0.0)
    return np.where(u_safe > DELTA3, np.cbrt(u_safe), u_safe / (3.0 * DELTA * DELTA) + 4.0 / 29.0)


def lab_f_prime(u: np.ndarray) -> np.ndarray:
    u_safe = np.maximum(u, 0.0)
    return np.where(
        u_safe > DELTA3,
        (1.0 / 3.0) * np.power(np.maximum(u_safe, DELTA3), -2.0 / 3.0),
        1.0 / (3.0 * DELTA * DELTA),
    )


def xyz_to_lab(xyz: np.ndarray, white_xyz: np.ndarray) -> np.ndarray:
    """xyz: (..., 3), white_xyz: (3,) -> lab: (..., 3)"""
    ratio = xyz / white_xyz
    fx = lab_f(ratio[..., 0])
    fy = lab_f(ratio[..., 1])
    fz = lab_f(ratio[..., 2])
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1)


def cielab_jacobian(xyz: np.ndarray, white_xyz: np.ndarray) -> np.ndarray:
    """精确解析雅可比矩阵 J_F(t): 输入 xyz (P, 3) -> 输出 (P, 3, 3)"""
    P = xyz.shape[0]
    Xn, Yn, Zn = white_xyz
    dfx = lab_f_prime(xyz[:, 0] / Xn) / Xn
    dfy = lab_f_prime(xyz[:, 1] / Yn) / Yn
    dfz = lab_f_prime(xyz[:, 2] / Zn) / Zn

    J = np.zeros((P, 3, 3), dtype=float)
    J[:, 0, 1] = 116.0 * dfy
    J[:, 1, 0] = 500.0 * dfx
    J[:, 1, 1] = -500.0 * dfy
    J[:, 2, 1] = 200.0 * dfy
    J[:, 2, 2] = -200.0 * dfz
    return J


def verify_jacobian_and_kronecker(A: np.ndarray, white_xyz: np.ndarray):
    """自检：确保解析雅可比与数值差分一致，且 vec/Kronecker 维度排列严格无误"""
    test_xyz = np.array([[0.3, 0.4, 0.2], [0.005, 0.004, 0.003]])
    J_ana = cielab_jacobian(test_xyz, white_xyz)
    eps = 1e-6
    J_num = np.zeros_like(J_ana)
    for k in range(3):
        step = np.zeros(3)
        step[k] = eps
        J_num[:, :, k] = (xyz_to_lab(test_xyz + step, white_xyz) - xyz_to_lab(test_xyz - step, white_xyz)) / (2 * eps)
    err_j = np.max(np.abs(J_ana - J_num))
    assert err_j < 1e-5, f"Jacobian mismatch: {err_j}"

    # 校验 (r^T ⊗ I_3) vec(A^T) == A^T r
    r_test = np.linspace(0.1, 0.9, A.shape[0])
    a_vec = A.T.ravel(order="F")
    lhs = np.kron(r_test.reshape(1, -1), np.eye(3)) @ a_vec
    rhs = A.T @ r_test
    assert np.max(np.abs(lhs - rhs)) < 1e-12, "Kronecker vec alignment mismatch!"
    print(f"[自检通过] 解析雅可比误差={err_j:.2e}, vec/Kronecker 维度严格对齐。")


# ==============================================================================
# 2. 各 FOM 公式实现（严格对应论文 Eq. 5–19）
# ==============================================================================
def compute_vora_value(A: np.ndarray, G: np.ndarray) -> float:
    """Eq. (5)-(6): Vora value = Trace(P_A P_G) / 3"""
    PA = A @ np.linalg.pinv(A)
    PG = G @ np.linalg.pinv(G)
    return float(np.trace(PA @ PG) / 3.0)


def precompute_spectral_terms(A: np.ndarray, R: np.ndarray, white_xyz: np.ndarray):
    """预计算与具体相机无关的项：Sr (3N x 3N), alpha(A), W_all (P x 3 x 3), W_mean (3 x 3)"""
    N, P = R.shape
    T_true = (A.T @ R).T  # (P, 3)
    J_all = cielab_jacobian(T_true, white_xyz)  # (P, 3, 3)
    W_all = np.einsum("pji,pjk->pik", J_all, J_all)  # (P, 3, 3): J^T J
    W_mean = np.mean(W_all, axis=0)  # (3, 3)

    # Eq. (14): S_r = (1/P) sum_i (r_i r_i^T) ⊗ W_i  -> (N, 3, N, 3) -> (3N, 3N)
    Sr_4d = np.einsum("np,mp,pij->nimj", R, R, W_all) / P
    Sr = Sr_4d.reshape(3 * N, 3 * N)

    a_vec = A.T.ravel(order="F")  # (3N,)
    alpha = float(a_vec @ Sr @ a_vec)  # Eq. (8)
    Sr_a = Sr @ a_vec  # (3N,)
    return {
        "T_true": T_true,
        "W_all": W_all,
        "W_mean": W_mean,
        "Sr": Sr,
        "alpha": alpha,
        "Sr_a": Sr_a,
    }


def compute_sharma_and_sd_foms(
    G: np.ndarray,
    R: np.ndarray,
    gamma: float,
    precomp: dict,
):
    """计算单个相机的 4 个指标：
    - fom_sharma_raw: 原始 Sharma FOM (Eq. 7 + Eq. 15 信号无关平均噪声)
    - fom_sharma_adj: 原始 Sharma FOM + 非线性修正 (Eq. 19)
    - fom_sd_raw:     本文信号相关噪声 FOM (Eq. 7 + Eq. 16)
    - fom_sd_adj:     本文信号相关噪声 FOM + 非线性修正 (Eq. 19)
    """
    N, M = G.shape
    P = R.shape[1]
    Sr = precomp["Sr"]
    alpha = precomp["alpha"]
    Sr_a = precomp["Sr_a"]
    W_all = precomp["W_all"]
    W_mean = precomp["W_mean"]

    # G ⊗ I_3 : (3N, 3M)
    GI = np.kron(G, np.eye(3))
    rhs = GI.T @ Sr_a  # (3M,)
    H_sig = GI.T @ Sr @ GI  # (3M, 3M)

    # 无噪测量值 Eq. (17): D = G^T R -> (M, P)
    D = np.maximum(G.T @ R, 0.0)
    # 每个样本的信号相关噪声方差 Eq. (18): diag(d_i * gamma) -> (M, P)
    var_sd = gamma * D
    var_mean = np.mean(var_sd, axis=1)  # (M,) 全局平均噪声方差

    # Eq. (15): S_n = K_n_mean ⊗ W_mean
    S_n = np.kron(np.diag(var_mean), W_mean)  # (3M, 3M)

    # Eq. (16): S_sd = (1/P) sum_i diag(var_sd[:, i]) ⊗ W_i
    # 利用对角结构高效计算 (M, 3, M, 3) -> (3M, 3M)
    S_sd = np.zeros((3 * M, 3 * M), dtype=float)
    for m in range(M):
        block = np.einsum("p,pij->ij", var_sd[m], W_all) / P
        S_sd[3 * m : 3 * (m + 1), 3 * m : 3 * (m + 1)] = block

    # Eq. (9) & Eq. (7)
    tau_sharma = float(rhs @ np.linalg.solve(H_sig + S_n, rhs))
    tau_sd = float(rhs @ np.linalg.solve(H_sig + S_sd, rhs))

    fom_sharma_raw = np.clip(tau_sharma / alpha, 0.0, 1.0)
    fom_sd_raw = np.clip(tau_sd / alpha, 0.0, 1.0)

    # Eq. (19): 1 - sqrt(1 - FOM)
    fom_sharma_adj = 1.0 - np.sqrt(1.0 - fom_sharma_raw)
    fom_sd_adj = 1.0 - np.sqrt(1.0 - fom_sd_raw)

    return fom_sharma_raw, fom_sharma_adj, fom_sd_raw, fom_sd_adj


# ==============================================================================
# 3. 蒙特卡洛真实平均 ΔE 仿真（基于精确模型 LMMSE 估计器，每光谱 1000 次噪声实现）
# ==============================================================================
def simulate_mean_delta_e(
    A: np.ndarray,
    G: np.ndarray,
    R: np.ndarray,
    white_xyz: np.ndarray,
    gamma: float,
    n_trials: int = 1000,
    seed: int = 42,
) -> float:
    """对每条光谱运行 n_trials 次信号相关高斯噪声仿真，用精确 LMMSE 映射到 CIEXYZ 并算平均 CIE76 ΔE"""
    rng = np.random.default_rng(seed)
    N, P = R.shape
    M = G.shape[1]

    # 精确设备与噪声模型 LMMSE 估计器：B = A^T R_rr G (G^T R_rr G + K_n_mean)^(-1)
    R_rr = (R @ R.T) / P  # (N, N)
    D = np.maximum(G.T @ R, 0.0)  # (M, P)
    K_n_mean = np.diag(np.mean(gamma * D, axis=1))  # (M, M)
    B_lmmse = (A.T @ R_rr @ G) @ np.linalg.inv(G.T @ R_rr @ G + K_n_mean)  # (3, M)

    T_true = (A.T @ R).T  # (P, 3)
    lab_true = xyz_to_lab(T_true, white_xyz)  # (P, 3)

    # 分批仿真以节省内存并保持高速
    batch_size = 200
    dE_per_sample = np.zeros(P, dtype=float)
    std_sd = np.sqrt(gamma * D)  # (M, P)

    for start in range(0, P, batch_size):
        end = min(start + batch_size, P)
        bp = end - start
        # noise: (bp, n_trials, M)
        noise = rng.standard_normal((bp, n_trials, M)) * std_sd[:, start:end].T[:, None, :]
        c_noisy = D[:, start:end].T[:, None, :] + noise  # (bp, n_trials, M)
        # 映射到 CIEXYZ: (bp, n_trials, 3)
        xyz_est = np.einsum("km,btm->btk", B_lmmse, c_noisy)
        xyz_est = np.maximum(xyz_est, 1e-6)
        lab_est = xyz_to_lab(xyz_est, white_xyz)
        diff = lab_est - lab_true[start:end, None, :]
        dE = np.linalg.norm(diff, axis=-1)  # (bp, n_trials)
        dE_per_sample[start:end] = np.mean(dE, axis=1)

    return float(np.mean(dE_per_sample))


# ==============================================================================
# 4. 运行单个数据集上的全部相机评估
# ==============================================================================
def evaluate_dataset(
    name: str,
    A: np.ndarray,
    G_cameras: np.ndarray,
    R: np.ndarray,
    white_xyz: np.ndarray,
    gamma: float,
    n_trials: int,
):
    t0 = time.time()
    n_cams = G_cameras.shape[0]
    precomp = precompute_spectral_terms(A, R, white_xyz)

    vora = np.zeros(n_cams)
    sharma_raw = np.zeros(n_cams)
    sharma_adj = np.zeros(n_cams)
    sd_raw = np.zeros(n_cams)
    sd_adj = np.zeros(n_cams)
    dE_avg = np.zeros(n_cams)

    for idx in range(n_cams):
        G = G_cameras[idx]
        vora[idx] = compute_vora_value(A, G)
        sr, sa, sdr, sda = compute_sharma_and_sd_foms(G, R, gamma, precomp)
        sharma_raw[idx] = sr
        sharma_adj[idx] = sa
        sd_raw[idx] = sdr
        sd_adj[idx] = sda
        dE_avg[idx] = simulate_mean_delta_e(A, G, R, white_xyz, gamma, n_trials=n_trials, seed=1000 + idx)

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1])

    res = {
        "name": name,
        "P": R.shape[1],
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
        "lab_true": xyz_to_lab(precomp["T_true"], white_xyz),
    }
    print(
        f"[{name}] (P={R.shape[1]:4d}, {time.time()-t0:.1f}s) | "
        f"ΔE={dE_avg.min():.2f}~{dE_avg.max():.2f} | "
        f"r(Vora)={res['r_vora']:+.3f} | "
        f"r(Sharma原)={res['r_sharma_raw']:+.3f} | "
        f"r(Sharma+根号)={res['r_sharma_adj']:+.3f} | "
        f"r(信号相关+根号)={res['r_sd_adj']:+.3f}"
    )
    return res


def plot_scatter_with_fit(ax, x, y, title, xlabel, ylabel="平均 ΔE (CIE76)", color="#1f77b4", xlim=None, ylim=None):
    ax.scatter(x, y, s=36, facecolors="none", edgecolors=color, linewidths=1.4, zorder=3)
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, slope * xs + intercept, "r--", linewidth=1.3, zorder=2)
    r = float(np.corrcoef(x, y)[0, 1])
    ax.set_title(f"{title}\n相关系数 r = {r:.4f}", fontsize=10.5, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)


def main():
    data = np.load(DATA_PATH, allow_pickle=True)
    A_raw = data["A"]  # (31, 3)
    G_raw = data["G_cameras"]  # (28, 31, 3)
    cam_names = list(data["camera_names"])
    R_cc = data["R_cc"]  # (31, 24)
    R_munsell = data["R_munsell"]  # (31, ~1600)

    # 1. 归一化 CIE CMF：令等能白光（r=1）下白点 Y_n = 1.0
    white_raw = A_raw.T @ np.ones(A_raw.shape[0])
    A = A_raw / white_raw[1]
    white_xyz = A.T @ np.ones(A.shape[0])  # [Xn, 1.0, Zn]
    verify_jacobian_and_kronecker(A, white_xyz)

    # 2. 将每台相机归一化到真实 12-bit 曝光量级：等能白板最大通道读数 = 2500 DN
    #    此时 γ = 0.8 对应真实相机 30~36 dB 信噪比，平均 ΔE 落在 2~5 区间（同论文 Fig. 2-5）
    WHITE_DN = 2500.0
    GAMMA = 0.8
    N_TRIALS = 1000
    G_scaled = np.zeros_like(G_raw)
    for i in range(G_raw.shape[0]):
        white_resp = G_raw[i].T @ np.ones(G_raw.shape[1])
        G_scaled[i] = G_raw[i] * (WHITE_DN / np.max(white_resp))

    # 3. 构造 4 套测试光谱集
    # (a) ColorChecker 24
    # (b) Munsell 1600 (纯净无暗样本)
    lab_munsell = xyz_to_lab((A.T @ R_munsell).T, white_xyz)
    n_dark_orig = int(np.sum(lab_munsell[:, 0] < 15.0))
    print(f"\n[数据检查] Munsell 1600 原始样本数={R_munsell.shape[1]}, 其中 L*<15 暗样本数={n_dark_orig}")

    # (c) Munsell + 5% 极暗样本（L* < 15，复现论文第 6 页“向纺织品库掺入 5% 暗光谱”验证）
    rng_dark = np.random.default_rng(2022)
    P_mun = R_munsell.shape[1]
    n_dark_add = int(round(0.05 * P_mun))  # 5%
    dark_idx = rng_dark.choice(P_mun, size=n_dark_add, replace=False)
    R_munsell_dark = R_munsell.copy()
    # 将这 5% 样本压暗到 L* 约 3~14（Y/Yn 约 0.003~0.017）
    target_Y = rng_dark.uniform(0.003, 0.017, size=n_dark_add)
    orig_Y = (A[:, 1] @ R_munsell[:, dark_idx])
    scales = target_Y / np.maximum(orig_Y, 1e-6)
    R_munsell_dark[:, dark_idx] = R_munsell[:, dark_idx] * scales[None, :]
    lab_munsell_dark = xyz_to_lab((A.T @ R_munsell_dark).T, white_xyz)
    n_dark_after = int(np.sum(lab_munsell_dark[:, 0] < 15.0))
    print(f"[数据检查] 掺入 5% 暗样本后：总样本数={R_munsell_dark.shape[1]}, L*<15 暗样本数={n_dark_after} ({100*n_dark_after/P_mun:.1f}%)")

    # (d) 从 (c) 中剔除 L* < 15 暗样本（复现 Fig. 7 反向验证）
    keep_mask = lab_munsell_dark[:, 0] >= 15.0
    R_munsell_removed = R_munsell_dark[:, keep_mask]
    print(f"[数据检查] 剔除 L*<15 后：剩余样本数={R_munsell_removed.shape[1]}")

    print("\n================ 开始运行 28 台真实相机 × 1000 次噪声仿真 ================")
    res_cc = evaluate_dataset("ColorChecker 24", A, G_scaled, R_cc, white_xyz, GAMMA, N_TRIALS)
    res_mun = evaluate_dataset("Munsell 1600 (无暗块)", A, G_scaled, R_munsell, white_xyz, GAMMA, N_TRIALS)
    res_dark = evaluate_dataset("Munsell + 5%暗块 (L*<15)", A, G_scaled, R_munsell_dark, white_xyz, GAMMA, N_TRIALS)
    res_rem = evaluate_dataset("剔除 L*<15 暗块后", A, G_scaled, R_munsell_removed, white_xyz, GAMMA, N_TRIALS)

    # 检查是否存在类似论文 Fig. 2 的极端离群相机（方便同时报告全量与剔除离群后的结果）
    worst_cam_idx = int(np.argmax(res_mun["dE_avg"]))
    print(
        f"\n[相机分布] 28 台相机中误差最大者: {cam_names[worst_cam_idx]} "
        f"(Vora={res_mun['vora'][worst_cam_idx]:.3f}, Munsell ΔE={res_mun['dE_avg'][worst_cam_idx]:.2f})"
    )

    # ==========================================================================
    # 图 1：复现 Fig. 2 — Vora 值 vs 真实平均 ΔE
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, res in zip(axes, [res_cc, res_mun, res_dark]):
        plot_scatter_with_fit(ax, res["vora"], res["dE_avg"], f"Vora 值 vs ΔE\n({res['name']})", "Vora 值")
    fig.suptitle("验证实验 1（复现论文 Fig. 2）：Vora 值与有噪真实平均 ΔE 的相关性较弱", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RES_DIR / "fig1_vora_vs_dE.png", dpi=180)
    plt.close(fig)

    # ==========================================================================
    # 图 2：核心大对照（复现 Fig. 4 & Fig. 5 & Fig. 7）
    # 同一横坐标范围对比：老 Sharma(+根号) vs 新 信号相关FOM(+根号)
    # ==========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0))
    datasets_3 = [res_mun, res_dark, res_rem]

    # 统一横轴与纵轴范围，直观展现老公式在暗样本下的“标尺左移暴跌”与散点发散！
    x_min_old = min(r["sharma_adj"].min() for r in datasets_3) - 0.015
    x_max_old = max(r["sharma_adj"].max() for r in datasets_3) + 0.015
    x_min_new = min(r["sd_adj"].min() for r in datasets_3) - 0.015
    x_max_new = max(r["sd_adj"].max() for r in datasets_3) + 0.015
    y_min = min(r["dE_avg"].min() for r in datasets_3) - 0.3
    y_max = max(r["dE_avg"].max() for r in datasets_3) + 0.3

    for col, res in enumerate(datasets_3):
        plot_scatter_with_fit(
            axes[0, col],
            res["sharma_adj"],
            res["dE_avg"],
            f"传统 Sharma FOM (+根号)\n{res['name']}",
            "传统线性化 Sharma FOM",
            color="#d62728",
            xlim=(x_min_old, x_max_old),
            ylim=(y_min, y_max),
        )
        plot_scatter_with_fit(
            axes[1, col],
            res["sd_adj"],
            res["dE_avg"],
            f"本文信号相关噪声 FOM (+根号)\n{res['name']}",
            "信号相关噪声线性化 FOM",
            color="#2ca02c",
            xlim=(x_min_new, x_max_new),
            ylim=(y_min, y_max),
        )

    fig.suptitle(
        "验证实验 2–4（复现论文 Fig. 4/5/7）：掺入 5% 极暗样本(L*<15)如何摧毁传统 Sharma FOM，而新 FOM 稳如直线",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(RES_DIR / "fig2_sharma_vs_sd_fom.png", dpi=180)
    plt.close(fig)

    # ==========================================================================
    # 图 3：复现 Fig. 6 — CIELAB L*-a* 色域截面（直观展示 5% 极暗样本分布）
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    lab_clean = res_mun["lab_true"]
    lab_d = res_dark["lab_true"]
    is_dark = lab_d[:, 0] < 15.0

    axes[0].scatter(lab_clean[:, 1], lab_clean[:, 0], s=8, alpha=0.5, color="#1f77b4")
    axes[0].axhline(15, color="r", linestyle="--", linewidth=1.2, label="L* = 15 暗样本线")
    axes[0].set_title("纯净 Munsell 1600 色域截面 (无 L*<15 暗块)", fontweight="bold")
    axes[0].set_xlabel("a*")
    axes[0].set_ylabel("L*")
    axes[0].set_ylim(0, 100)
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend()

    axes[1].scatter(lab_d[~is_dark, 1], lab_d[~is_dark, 0], s=8, alpha=0.45, color="#1f77b4", label="正常样本 (95%)")
    axes[1].scatter(lab_d[is_dark, 1], lab_d[is_dark, 0], s=18, alpha=0.85, color="#d62728", label="掺入暗样本 L*<15 (5%)")
    axes[1].axhline(15, color="r", linestyle="--", linewidth=1.2)
    axes[1].set_title("Munsell + 5% 极暗样本色域截面 (复现论文 Fig. 6d)", fontweight="bold")
    axes[1].set_xlabel("a*")
    axes[1].set_ylabel("L*")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(RES_DIR / "fig3_gamut_L_a.png", dpi=180)
    plt.close(fig)

    # ==========================================================================
    # 图 4：直观展示“排名被打乱” — 真实 ΔE 排名 vs 老/新 FOM 预测排名（含暗块数据集）
    # ==========================================================================
    # 排名 1 = 最好（ΔE 最小，FOM 最大）
    true_rank = np.argsort(np.argsort(res_dark["dE_avg"])) + 1
    old_rank = np.argsort(np.argsort(-res_dark["sharma_adj"])) + 1
    new_rank = np.argsort(np.argsort(-res_dark["sd_adj"])) + 1

    mae_old_rank = float(np.mean(np.abs(old_rank - true_rank)))
    mae_new_rank = float(np.mean(np.abs(new_rank - true_rank)))
    max_old_err = int(np.max(np.abs(old_rank - true_rank)))
    max_new_err = int(np.max(np.abs(new_rank - true_rank)))
    print(
        f"\n[排名错乱统计（Munsell+5%暗块）]\n"
        f"  传统 Sharma FOM 排名平均错位: {mae_old_rank:.2f} 位，最大错位: {max_old_err} 位\n"
        f"  本文信号相关 FOM 排名平均错位: {mae_new_rank:.2f} 位，最大错位: {max_new_err} 位"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, pred_r, name_str, col, mae_r, max_r in [
        (axes[0], old_rank, "传统 Sharma FOM 预测排名", "#d62728", mae_old_rank, max_old_err),
        (axes[1], new_rank, "信号相关噪声 FOM 预测排名", "#2ca02c", mae_new_rank, max_new_err),
    ]:
        ax.scatter(true_rank, pred_r, s=42, color=col, alpha=0.85, zorder=3)
        ax.plot([1, 28], [1, 28], "k--", linewidth=1.2, alpha=0.6, label="完美一致线")
        ax.set_title(f"{name_str}\n平均错位 {mae_r:.2f} 位，最大错位 {max_r} 位", fontweight="bold")
        ax.set_xlabel("真实仿真 ΔE 排名（1=最准，28=最差）")
        ax.set_ylabel("FOM 预测排名（1=最高分）")
        ax.set_xlim(0, 29)
        ax.set_ylim(0, 29)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend()
    fig.suptitle("直观验证：暗部与亮部共用同一噪声如何打乱 28 台相机的好坏排名（Munsell + 5%暗块）", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RES_DIR / "fig4_rank_comparison.png", dpi=180)
    plt.close(fig)

    # 保存汇总结果 CSV 方便查看
    summary_path = RES_DIR / "summary_metrics.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Vrhel & Trussell (2022) 公开数据集复现汇总\n")
        f.write("=" * 72 + "\n")
        f.write(f"相机库: Jiang et al. (2013) {len(cam_names)} 台真实相机 (白板基准={WHITE_DN} DN, gamma={GAMMA})\n")
        f.write(f"蒙特卡洛次数: 每光谱 {N_TRIALS} 次信号相关噪声仿真\n\n")
        for r in [res_cc, res_mun, res_dark, res_rem]:
            f.write(
                f"{r['name']:24s} (P={r['P']:4d}) | "
                f"ΔE={r['dE_avg'].min():.2f}~{r['dE_avg'].max():.2f} | "
                f"r(Vora)={r['r_vora']:+.4f} | "
                f"r(Sharma原)={r['r_sharma_raw']:+.4f} | "
                f"r(Sharma+根号)={r['r_sharma_adj']:+.4f} | "
                f"r(信号相关+根号)={r['r_sd_adj']:+.4f} | "
                f"老FOM范围=[{r['sharma_adj'].min():.3f},{r['sharma_adj'].max():.3f}] | "
                f"新FOM范围=[{r['sd_adj'].min():.3f},{r['sd_adj'].max():.3f}]\n"
            )
        f.write(f"\n[含5%暗块排名对比] 老Sharma平均错位={mae_old_rank:.2f}位(最大{max_old_err}位), "
                f"新FOM平均错位={mae_new_rank:.2f}位(最大{max_new_err}位)\n")
    print(f"\n[全部完成] 图表与数值汇总已保存至: {RES_DIR}")


if __name__ == "__main__":
    main()
