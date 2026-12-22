"""从官方公开学术仓库下载并整理 Vrhel & Trussell (2022) 复现所需的真实公开数据集：
1. Jiang et al. (WACV 2013) 28 台真实相机光谱灵敏度（GitHub 镜像）
2. ColorChecker DC 240 色块实测反射光谱（同仓库 CCDC_meas.mat）
3. ColorChecker Classic 24 色块（Ohta，colour-science GitHub）
4. UEF Munsell Glossy 1600 真实孟塞尔色片反射光谱（Zenodo 官方归档 3269918）
5. 官方 ISO 11664-1 / CIE 1931 2° 标准观察者配色函数 (400..700 nm, 10 nm 步长)
"""

from pathlib import Path
import io
import json
import re
import gzip
import subprocess
import urllib.request
import urllib.parse
import numpy as np
from scipy.io import loadmat

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

WL = np.arange(400, 701, 10, dtype=float)  # 400..700 nm, step 10 nm (N=31)

# 官方 CIE 1931 2° 标准观察者配色函数 (400..700 nm, 10 nm 间隔, ISO 11664-1)
CIE_1931_2DEG_400_700_10NM = np.array(
    [
        [0.014310, 0.000396, 0.067850],  # 400
        [0.043510, 0.001210, 0.207400],  # 410
        [0.134380, 0.004000, 0.645600],  # 420
        [0.283900, 0.011600, 1.385600],  # 430
        [0.348280, 0.023000, 1.747060],  # 440
        [0.336200, 0.038000, 1.772110],  # 450
        [0.290800, 0.060000, 1.669200],  # 460
        [0.195360, 0.090980, 1.287640],  # 470
        [0.095640, 0.139020, 0.812950],  # 480
        [0.032010, 0.208020, 0.465180],  # 490
        [0.004900, 0.323000, 0.272000],  # 500
        [0.009300, 0.503000, 0.158200],  # 510
        [0.063270, 0.710000, 0.078250],  # 520
        [0.165500, 0.862000, 0.042160],  # 530
        [0.290400, 0.954000, 0.020300],  # 540
        [0.433450, 0.994950, 0.008750],  # 550
        [0.594500, 0.995000, 0.003900],  # 560
        [0.762100, 0.952000, 0.002100],  # 570
        [0.916300, 0.870000, 0.001650],  # 580
        [1.026300, 0.757000, 0.001100],  # 590
        [1.062200, 0.631000, 0.000800],  # 600
        [1.002600, 0.503000, 0.000340],  # 610
        [0.854450, 0.381000, 0.000190],  # 620
        [0.642400, 0.265000, 0.000050],  # 630
        [0.447900, 0.175000, 0.000020],  # 640
        [0.283500, 0.107000, 0.000000],  # 650
        [0.164900, 0.061000, 0.000000],  # 660
        [0.087400, 0.032000, 0.000000],  # 670
        [0.046770, 0.017000, 0.000000],  # 680
        [0.022700, 0.008210, 0.000000],  # 690
        [0.011359, 0.004102, 0.000000],  # 700
    ],
    dtype=float,
)


def http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Python-urllib/3.14"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_jiang_28_cameras_and_ccdc():
    print("[1/3] 正在下载 Jiang et al. (2013) 28 台真实相机灵敏度 + ColorChecker DC 240...")
    tree_url = "https://api.github.com/repos/sobotka/camera-spectral-sensitivity/git/trees/HEAD?recursive=1"
    tree = json.loads(http_get(tree_url).decode("utf-8")).get("tree", [])
    mat_paths = sorted(
        x["path"] for x in tree if x["path"].startswith("camSpecSensitivity/cmf_") and x["path"].endswith(".mat")
    )

    base = "https://raw.githubusercontent.com/sobotka/camera-spectral-sensitivity/master/"
    cam_names = []
    cam_arrays = []

    for path in mat_paths:
        raw_bytes = http_get(base + urllib.parse.quote(path))
        mat = loadmat(io.BytesIO(raw_bytes))
        if all(c in mat for c in ("r", "g", "b")):
            arr = np.column_stack([mat["r"].ravel(), mat["g"].ravel(), mat["b"].ravel()]).astype(float)
        else:
            raise ValueError(f"无法解析 {path}")
        arr_31 = np.maximum(arr[:31, :3], 0.0)  # 400..700 nm (31点)
        cam_names.append(Path(path).stem.replace("cmf_", ""))
        cam_arrays.append(arr_31)

    G_all = np.stack(cam_arrays, axis=0)  # (28, 31, 3)
    print(f"      [OK] 28 台相机: shape={G_all.shape}")

    # ColorChecker DC 240 色块 (CCDC_meas.mat: lambda 380..730 @ 10nm, 36x240)
    ccdc_mat = loadmat(io.BytesIO(http_get(base + "CCDC_meas.mat")), simplify_cells=True)["CCDC_meas"]
    wl_ccdc = np.asarray(ccdc_mat["lambda"], dtype=float).ravel()
    spec_ccdc = np.asarray(ccdc_mat["spectra"], dtype=float)
    idx_ccdc = np.searchsorted(wl_ccdc, WL)
    R_ccdc = np.clip(spec_ccdc[idx_ccdc, :], 0.0, 1.0)
    print(f"      [OK] ColorChecker DC 240: wl={wl_ccdc[0]}..{wl_ccdc[-1]}nm -> shape={R_ccdc.shape}")
    return G_all, cam_names, R_ccdc


def fetch_colorchecker_24():
    print("[2/3] 正在获取 ColorChecker Classic 24 色 (Ohta)...")
    url = "https://raw.githubusercontent.com/colour-science/colour/develop/colour/characterisation/datasets/colour_checkers/sds.py"
    code = http_get(url).decode("utf-8")
    # 提取 DATA_COLORCHECKER_N_OHTA 区块（字典格式：{patch: {380: val, ...}}）
    m = re.search(r"DATA_COLORCHECKER_N_OHTA\s*=\s*(\{.*?\n\})\n", code, flags=re.S)
    if not m:
        # 备选：提取 DATA_BABELCOLOR_AVERAGE
        m = re.search(r"DATA_BABELCOLOR_AVERAGE\s*:\s*[^=]*=\s*(\{.*?\n\})\n", code, flags=re.S)
    if not m:
        raise ValueError("未找到 ColorChecker 24 数据块")
    # 用安全字面量求值解析
    import ast
    data_dict = ast.literal_eval(m.group(1))
    specs = []
    for patch_name, wl_map in data_dict.items():
        if isinstance(wl_map, dict):
            wls = np.array(sorted(wl_map.keys()), dtype=float)
            vals = np.array([wl_map[w] for w in wls], dtype=float)
            specs.append(np.interp(WL, wls, vals))
    R_cc = np.clip(np.column_stack(specs), 0.0, 1.0)
    print(f"      [OK] ColorChecker 24: shape={R_cc.shape}")
    return R_cc


def fetch_uef_munsell_1600():
    print("[3/3] 正在从 Zenodo 官方归档 (3269918) 下载 UEF Munsell Glossy 1600 (4.8 MB)...")
    gz_path = DATA_DIR / "munsell380_780_1_glossy.mat.gz"
    url = "https://zenodo.org/api/records/3269918/files/munsell380_780_1_glossy.mat.gz/content"
    if not gz_path.exists() or gz_path.stat().st_size < 1_000_000:
        subprocess.run(["curl.exe", "-sL", "-o", str(gz_path), url], check=True)
    raw = gzip.decompress(gz_path.read_bytes())
    mat = loadmat(io.BytesIO(raw))
    arr = None
    for k, v in mat.items():
        if k.startswith("__"):
            continue
        if isinstance(v, np.ndarray) and v.ndim == 2 and (401 in v.shape):
            arr = v.astype(float)
            if arr.shape[1] == 401 and arr.shape[0] != 401:
                arr = arr.T
            break
    if arr is None:
        raise ValueError(f"无法解析 Munsell mat 文件: {[k for k in mat if not k.startswith('__')]}")
    wl_src = np.arange(380, 781, 1, dtype=float)  # 401 点 (380..780nm @ 1nm)
    idx = np.searchsorted(wl_src, WL)
    R_mun = np.clip(arr[idx, :], 0.0, 1.0)
    valid = np.all(np.isfinite(R_mun), axis=0) & (np.max(R_mun, axis=0) > 1e-4)
    R_mun = R_mun[:, valid]
    print(f"      [OK] UEF Munsell Glossy 1600: shape={R_mun.shape}, min={R_mun.min():.4f}, max={R_mun.max():.4f}")
    return R_mun


def main():
    A = CIE_1931_2DEG_400_700_10NM
    G_all, cam_names, R_ccdc = fetch_jiang_28_cameras_and_ccdc()
    R_cc = fetch_colorchecker_24()
    R_munsell = fetch_uef_munsell_1600()

    out_path = DATA_DIR / "vrhel2022_public_data.npz"
    np.savez(
        out_path,
        wavelengths=WL,
        A=A,
        G_cameras=G_all,
        camera_names=np.array(cam_names, dtype=object),
        R_cc=R_cc,
        R_ccdc=R_ccdc,
        R_munsell=R_munsell,
    )
    print(f"\n[全部就绪] 真实公开数据集已打包保存至: {out_path}")


if __name__ == "__main__":
    main()
