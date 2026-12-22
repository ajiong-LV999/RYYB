# 光谱输入与来源

新增 [手机与佳能相机 SSF 库](camera_ssf/README.md)，含 22 组三通道数据与逐文件出处。第七篇用它和图 14 共同对照。前六篇原有五张输入表保持不变。

整理日期为 2026-12-14。每个 CSV 首行为列名，第一列是递增的波长 nm，其他各列为一条曲线。复算只需要本目录的 5 个 CSV。保留数据的原始采样点或明确记录的变换，未保留整本刊物和重复压缩包。

## 模组响应

[ssf_fig14.csv](ssf_fig14.csv) 含 RGGB 的 R/G/B 和 RYYB 的 R/Y/B，380–730 nm，步长 5 nm。**图像估读，绝对尺度未知**。来源为华为研究刊物 Communications of HUAWEI RESEARCH，2025 年 6 月第 8 期，Li 等 [Computational Photography: The Rise of Mobile Photography Technology，印刷页 57 图 14](https://www-file.huawei.com/admin/asset/v1/pro/view/8e6c02b4c8cf43a89c715ff65eddd060.pdf#page=61)。图注称典型响应，无型号、刻度、物理单位和跨图定标信息。曲线仅供验证机理，不能推算某款产品的 QE、满阱、通光量百分比或真实增益。

- 复现命令为 `python data/fig14.py 原刊.pdf`，会重新生成估读 CSV。仅此步骤需要 pypdfium2（测试 5.14.0）和 Pillow。原刊 SHA-256 为 `a743b31ad7829e200b94e3021c959697d5d39f527bfdb429bc584a3919077cfc`。
- 读取 PDF 第 61 页三幅内嵌位图，用对应颜色相对另两色的优势定位曲线，缺失点插值。中图绿色线表示黄滤光通道。以右图三条标准曲线联合拟合得到横坐标 λ ≈ 380.6 + 1.30 x，x 是各图从左起的像素序号。右图拟合 RMSE 约 0.0107（CMF 原量级）。**左右图裁边和绘图尺度可能不同**，该残差不能当作传感器波长误差。
- 两个模组图都用 (289 − 像素纵坐标)/284 作为相对响应，做三点平滑并插值。左边缘前 7 列置零，RGGB 的 390 nm 绿色孤点由相邻两点插值。陡峭边缘、近零尾部和曲线重叠区不确定性较大。小数位用于数值复现。以真实 SSF 替换后无需运行提取脚本。

## 色卡反射谱

|文件|机构与原始入口|本地变换|
|---|---|---|
|[train190.csv](train190.csv)|Academy Software Foundation / rawtoaces-data，[training_spectral.json](https://github.com/AcademySoftwareFoundation/rawtoaces-data/blob/main/data/training/training_spectral.json)，2017-04-16，scitech，Apache-2.0，附[许可](LICENSE-rawtoaces.txt)|380–780 nm，每 5 nm，81×190。将 main 数据转成列式 CSV，保留 patch1…patch190。原 JSON SHA-256 为 `1b63cc85f7cf521bf80450fc60172a424a551cc690fdb05313b2cfa7aaa66da1`。|
|[test24.csv](test24.csv)|BabelColor [ColorChecker 数据页](https://babelcolor.com/colorchecker-2.htm)，[30 张色卡平均 CGATS 原表](https://babelcolor.com/index_htm_files/CC_Avg30_spectrum_CGATS.txt)，2012-04-13|380–730 nm，每 10 nm，36×24。转置后按色卡行排列 A1…F1、A2…F2、A3…F3、A4…F4。A1 深肤色，A4 白，F4 黑。保留原始小数。|

采用需求中明确描述的 190 色拟合方案。未确认“180 色卡”的具体型号，180×180 另指每块图像尺寸。公开 190 色与内网板卡的对应关系未知。两套来源分开使用，不能保证光谱互不相似。190 色原表中 85、89、114、125、128 在部分波长超过 1，峰值 1.4394。主实验不裁剪，另按全波段剔除这 5 列复算。不要将这些值无条件解释为被动漫反射率。24 色平均谱不能替代实拍板卡的逐块测量。

## CIE 标准数据

[cmf.csv](cmf.csv) 保留 360–830 nm 的 1 nm 标准观察者函数。[lights.csv](lights.csv) 在 380–780 nm 每 5 nm 合并相对光谱功率分布。日光和 A 从 1 nm 表抽取，LED 保留 9 列原采样点。下列 MD5 均针对下载原件，逐项与 CIE 页面相符。

|来源与数据集 DOI|原文件|原 MD5|
|---|---|---|
|CIE 2019 [1931 2°](https://doi.org/10.25039/CIE.DS.xvudnb9b)|[XYZ](https://files.cie.co.at/Publications-datasets/CIE_xyz_1931_2deg.csv)|17cca777db64b17170f06f67ce9d3ab7|
|CIE 2022 [D50](https://doi.org/10.25039/CIE.DS.etgmuqt5)|[D50](https://files.cie.co.at/Publications-datasets/CIE_std_illum_D50.csv)|e72757c3078b58e78ba63051be4b27b0|
|CIE 2019 [D65](https://doi.org/10.25039/CIE.DS.hjfjmt59)|[D65](https://files.cie.co.at/Publications-datasets/CIE_std_illum_D65.csv)|03d4eb9b837c60671627c946fb534deb|
|CIE 2018 [A](https://doi.org/10.25039/CIE.DS.8jsxjrsn)|[A](https://files.cie.co.at/Publications-datasets/CIE_std_illum_A_1nm.csv)|ed0e4effb55d82b950c0912b6278a9d1|
|CIE 2018 [典型 LED](https://doi.org/10.25039/CIE.DS.vgssnyfg)|[LED](https://files.cie.co.at/Publications-datasets/CIE_illum_LEDs.csv)|91a73557fe319a085dd598ce96fa8ace|

CIE 数据来源与授权见 [CIE 数据目录](https://cie.co.at/data-tables)及各原数据集元数据。CIE 派生表按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 标注。其余数据权利归各原提供方，产品使用和对外分发前请核对相应条款。
