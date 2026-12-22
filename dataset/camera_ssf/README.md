# 相机光谱数据 · 2026-12-17

本目录包括 22 条三通道记录，合计 979 行。索引 [sources.csv](sources.csv) 保存逐条来源 URL、原文件 SHA-256、频点数及网格。数据表 [spectra.csv](spectra.csv) 每行是 id、波长 nm、红、中间、蓝。只抽取原表有效数字，不平滑、不归一化、不补零。数字写作十进制浮点值，末尾零可省略。不同来源比例不可比较。原有 [图 14 估读](../ssf_fig14.csv) 单独保留，在第七篇同时读取。新增数据不覆盖此前的工程输入。

## 证据分层

|索引标记|机型记录|数据与范围|
|---|---|---|
|measured · ASWF_Weta|Canon EOS 5D II、III、IV、R5|[Academy Software Foundation / Wētā Digital](https://github.com/AcademySoftwareFoundation/rawtoaces-data/tree/main/data/camera)，相对灵敏度，设备字段 lightsaber，380–780 nm 每 5 nm。四份 JSON 均用目录中的 Git blob SHA-1 校验。Apache-2.0，见[本地许可](../LICENSE-rawtoaces.txt)。|
|measured · Makabe2025|iPhone 15 Pro Max|[ICCV 2025 作者原始标定](https://github.com/lilika-makabe/camera-sensitivity-estimation-with-grating/blob/3316ba9ca3ccd93950444ea87eb07d5ba4a79ea9/data/cam_calib/iphone15promax.txt)，[论文](https://openaccess.thecvf.com/content/ICCV2025/papers/Makabe_Spectral_Sensitivity_Estimation_with_an_Uncalibrated_Diffraction_Grating_ICCV_2025_paper.pdf)。CAMSS 标明 Measured，头部 NFREQ 写 76，实际 38 行，380–750 nm 每 10 nm。只保留文件中可读数据。|
|reported_measured · IE2024_mirror|[Huawei Mate 20 Pro](https://cameraspectra.alexmihai.org/cameras/huawei-mate-20-pro/)、[iPhone XS Max](https://cameraspectra.alexmihai.org/cameras/apple-iphone-xs-max/)|Camera Spectra 标作 Image Engineering 2024 实测。镜像下载，仅有相机名，镜头及原始测量范围未核实。380–755 nm 每 5 nm 有数值，760–1050 nm 全空行已省略。许可未明确。|
|reported_measured · 论文数据转录|iPhone 11、12 Pro Max、两份 Canon 5D II 对照|[Solomatov 与 Akkaynak 的 ground-truths](https://github.com/COLOR-Lab-Eilat/Spectral-sensitivity-estimation/tree/e9958089605676c27437ea98665490d40f104d5d/data/ground-truths)，400–700 nm 每 10 nm。手机来自 [Tominaga 等 2021](https://doi.org/10.3390/s21154985)。佳能 J、K 按仓库标签分别为 [Jiang 等](https://www.gujinwei.org/research/camspec/db.html)和 Kawakami 等。转录不保证与首次发布的归一化或频率一致。Jiang 原库标注 CC BY-NC-SA 4.0。|
|estimated · Solomatov2023|所有 _est 记录|[ICCP 2023 预测表](https://github.com/COLOR-Lab-Eilat/Spectral-sensitivity-estimation/tree/e9958089605676c27437ea98665490d40f104d5d/data/predictions)，[论文](https://arxiv.org/abs/2304.11549)。由颜色映射矩阵与学习先验估计，400–700 nm 每 10 nm。不能作为裸传感器量子效率或物理 CFA 的真值。|

公开可下载与允许商业再分发是两件事。未明确许可的条目在本地保留数值及研究出处，外发或产品使用前需单独确认。数据使用应按原出处和相应许可处理，不能把本目录整体视为 Apache 许可。

## 机型对照

预测文件选 back-camera，未选择超广、长焦或前置。苹果设备标识对应关系按 [Camera Spectra 索引](https://cameraspectra.alexmihai.org/sitemap.xml) 与 [设备标识清单](https://github.com/fieldnotescommunities/ios-device-identifiers/blob/master/ios-device-identifiers.json) 交叉检查。XS 为 iPhone11,2，11 Pro 为 iPhone12,3，12 Pro 为 iPhone13,3，13 Pro 为 iPhone14,2，14 Pro / Pro Max 为 iPhone15,2 / 15,3。XS Max、11、12 Pro Max 的预测对照分别取 iPhone11,6、12,1、13,4。与不同来源的同名相机配对仅用于估计来源差异，不认定同一台设备或同一镜头。

P30Pro_est 文件名明确为 Rear Main Camera，但源表标为 red、green、blue。其第二通道不具备现有示意黄谱的长波覆盖特征，禁止用它标定真实 RYYB 进光量。Mate 40 Pro、P50 Pro、更新的华为主摄以及 iPhone 16、17 系列均未找到能核对机型和波长数值的合适公开表。未用近似机型或规格页替代。所有记录均按相机命名，未把 IMX 料号与这些测量文件强绑定。

## 复算

从项目根目录运行 研究代码/cameras.py。主表按共同 400–700 nm 每 10 nm 原始点计算。增补自测曲线时只需在两张 CSV 中添加相同 id 的数据及元信息，保持波长递增并包含该网格。measured、reported_measured、estimated 分别表示来自一手文件的测量、二手库标为测量、算法预测。不要根据机型商品名自动推断中间通道类型。
