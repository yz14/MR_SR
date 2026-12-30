# 私有临床 MR 成对数据（NIfTI / DICOM + Seg）适配与审计说明

## 模块结构

```text
MR_SR/
├── src/data/
│   ├── private_adapter.py         # 自动发现 manifest.csv 或 dcm_nii/dcm + seg、纯 Header 几何审计、受试者级无泄露划分
│   └── private_dataset.py         # PrivateMRPairedSRDataset：兼容 NIfTI 与 DICOM 序列 + 配对 Seg，复用统一 K-space 退化
└── scripts/data/
    ├── audit_private_mr.py        # 扫描 F:\MedData，输出面内像素间距/层厚分位数统计 + 生成受试者级 splits CSV
    └── verify_private_pipeline.py # 跑通 Dataset 并导出 HR（叠红边分割轮廓）vs 2D/1D K-space vs Bicubic 对比图
```

## 依赖（DICOM 目录读取需安装其一）

```powershell
pip install pydicom SimpleITK
```

## 运行命令

```powershell
cd D:\codes\hos_doc\codes\MR_SR

# 1. 扫描 F:\MedData 三批数据，统计面内分辨率与层厚分布，并生成受试者级划分清单
python scripts/data/audit_private_mr.py `
  --meddata-root F:\MedData `
  --tasks pelvic_organs liver_mr mra_vessel `
  --out-dir data/splits

# 2. 用 F:\MedData 跑通 Dataset 与 4x K-space 退化，并在 data/previews/ 导出带分割轮廓的对比图
python scripts/data/verify_private_pipeline.py `
  --splits-dir data/splits `
  --tasks pelvic_organs liver_mr mra_vessel `
  --scale 4
```
