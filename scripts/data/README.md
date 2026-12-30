# MRI 面内超分数据划分与 K-space 退化管线

**要从下载目录直接生成训练用的 `datasets/`**，请先看[公开数据规整](ORGANIZE.md#直接规整公开数据)。运行 `python scripts/data/prepare_public.py --dry-run` 核对数量，去掉 `--dry-run` 开始导入。下文保留独立建表及旧版退化验证用法。

## 目录归类

```text
MR_SR/
├── src/data/
│   ├── degradation.py        # 物理退化算子（复数 K-space 2D/1D 截断、幅度图 FFT 截断、Zero-filling、Hann 窗、Bicubic）
│   ├── splits.py             # 受试者级无泄露划分核心逻辑（IXI 按医院分层、M4Raw 尊重官方集、OASIS-1 默认 ood_test）
│   └── dataset.py            # 统一 PyTorch Dataset（MRIInPlaneSRDataset），兼容 .nii.gz / .h5 / .img
└── scripts/data/
    ├── build_splits.py       # 扫描 data/raw 生成 data/splits/*.csv
    └── verify_pipeline.py    # 端到端验证 + 导出 HR / 2D K-space / 1D PE / Bicubic 四联对比图
```

## 快速运行（本地样本 & 服务器全量通用）

```bash
# 1. 生成受试者级无泄露划分清单（自动断言 train ∩ val ∩ test == ∅）
python scripts/data/build_splits.py --data-root data/raw --out-dir data/splits

# 2. 用本地/服务器样本端到端跑通 Dataset 与 4× 退化，并在 data/previews/ 生成对比图
python scripts/data/verify_pipeline.py --data-root data/raw --splits-dir data/splits --scale 4
```
