# MRI 面内超分公开数据集下载脚本（零审批直下版）

本目录用于集中管理无需人工审批即可脚本直接拉取的公开 MRI 数据集，支持**本地轻量抽样验证（`--mode sample`）**与**服务器全量断点续传下载（`--mode full`）**。

## 目录结构

```text
scripts/download/
├── common.py           # 公共工具：HTTP 断点续传、MD5 校验、流式 tar/tar.gz 抽样解压
├── ixi.py              # IXI (T1 / T2 / PD + IXI.xls)
├── m4raw.py            # M4Raw V1.6 (0.3T 多线圈复数 K-space, fastMRI H5 格式)
├── oasis1.py           # OASIS-1 (临床脑部 T1w，支持 disc1..12)
├── cc359.py            # Calgary-Campinas CC-359 (CONP Portal + DataLad)
├── run_download.py     # 统一命令行入口
├── inspect_samples.py  # 样本维度/体素间距体检 + 切片 PNG 预览导出
└── README.md           # 使用说明
```

## 1. 本地轻量试下（推荐先跑 1–2 例确认格式）

`sample` 模式对 IXI 与 OASIS-1 采用**流式 tar/tar.gz 解压**（只拉前 1–2 例即断开，不下载整包），对 M4Raw V1.6 直接从 Hugging Face 拉单文件 `.h5`（每个约 12 MB）：

```bash
python scripts/download/run_download.py --datasets ixi m4raw oasis1 --mode sample --num-samples 2
python scripts/download/inspect_samples.py
```

预览图默认生成在 `data/previews/`，原始数据默认存放在 `data/raw/`（均已写入 `.gitignore`，不会进入 Git）。

## 2. 服务器全量下载

将 `scripts/download/` 复制到服务器后，指定大容量数据盘作为 `--out-dir` 即可：

```bash
# 如服务器在国内，先设置 Hugging Face 镜像加速 M4Raw 下载：
export HF_ENDPOINT=https://hf-mirror.com

# 全量下载 IXI (T1/T2/PD) + M4Raw V1.6 + OASIS-1：
python scripts/download/run_download.py \
  --datasets ixi m4raw oasis1 \
  --mode full \
  --ixi-modalities T1 T2 PD \
  --out-dir /data/MR_SR/raw

# 如需改用 Zenodo 官方压缩包下载 M4Raw V1.6：
python scripts/download/run_download.py \
  --datasets m4raw \
  --mode full \
  --m4raw-backend zenodo \
  --out-dir /data/MR_SR/raw

# 如需在 Linux 服务器拉取 Calgary-Campinas (CC-359, ~90 GB)：
# 先安装: pip install datalad && conda install -c conda-forge git-annex
python scripts/download/run_download.py \
  --datasets cc359 \
  --mode full \
  --out-dir /data/MR_SR/raw
```
