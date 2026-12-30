# 数据入库与混合实验

在项目根目录运行。先按[项目 README](../../README.md)设置 PowerShell 的 `$py` 和依赖路径。规整目录默认为 `datasets/`，可用各命令的 `--datasets-root` 指向独立数据盘。原始影像和 CSV 保留在原位置。

## 文件约定

```text
datasets/Example/
  imgs/sub001_T1.nii.gz
  segs/sub001_T1.nii.gz
  kspace/sub001_T1.h5
  splits/train.txt
  splits/valid.txt
  splits/test.txt
  meta.json
```

每个病例至少有一份影像或 K 空间，其余文件可选。按主干名精确匹配，文件名不能含空白。每个主干在全部清单中只写一次，同名 K 空间与影像并存时优先读取 K 空间。孤立标签、重复主干、缺失的清单文件引用和跨组患者均会触发错误。

每个 txt 文件用空格或制表符分隔相对路径与稳定的受试者 ID。允许空行和以 `#` 开头的注释。以下两行演示不同类型的输入。

```text
imgs/sub001_T1.nii.gz    sub001
kspace/sub002_T2.h5      sub002
```

`meta.json` 保存模态、受试者数、标签及 K 空间标志，`cases` 中按主干保存具体网格和转换信息。NIfTI 记录 X、Y、Z 形状及间距。复数 H5 读取 `kspace`，可选的 ISMRMRD 头中若有匹配矩阵的视野则提取面内间距。复数 NPY 与 H5 均按中心化频谱读取，支持 `[H,W]`、`[S,H,W]` 或 `[S,C,H,W]`。单层多线圈需保留首维 1。缺少几何信息时使用单位网格。训练张量为 `[S,1,H,W]`，如有分割，可从 `Volume.segmentation` 取得相应层。

## 直接规整公开数据

服务器上的原始文件已解压到 `data/raw/` 时，可从项目根目录运行。使用项目的 Python 环境即可，规整过程在 CPU 上完成。默认从脚本所在项目解析输入和输出路径。

```bash
cd ~/projects/yzhen/MR_SR
python scripts/data/prepare_public.py --dry-run
python scripts/data/prepare_public.py
```

第二条命令依次处理 IXI、M4Raw 和 OASIS-1。如果希望逐个运行，可以改用以下三个入口，或给统一入口加 `--datasets ixi m4raw` 选择子集。

```bash
python scripts/data/prepare_ixi.py
python scripts/data/prepare_m4raw.py
python scripts/data/prepare_oasis1.py
```

| 输入约定（相对 `data/raw/`） | 写入目录 | 划分规则 |
|---|---|---|
| `ixi/{T1,T2,PD}/` 下的 `.nii.gz` | `datasets/IXI/imgs/` | 同一受试者的各模态同组。沿用旧建表脚本，优先按医院分层，目标 70% / 15% / 15%，默认种子 42 |
| `m4raw/multicoil_{train,val,test}/` 下的 `.h5` | `datasets/M4Raw/kspace/` | 沿用来源目录分组，保留原始复数文件。同一受试者跨组时报错 |
| `oasis1/**/PROCESSED/MPRAGE/SUBJ_111/` 下的 `*_sbj_111.img` 或 `*_sbj_111.4dfp.img` 和各自同名的 `.hdr` | `datasets/OASIS-1/imgs/` | 将平均 T1 转为 `.nii.gz`，按 OAS1 受试者 ID 合并多次检查的分组。默认仅作外部测试，写入 `test.txt` 并保留 `source_split=ood_test` |

- 每个数据集同时生成 `meta.json` 和 `splits/{train,valid,test}.txt`。OASIS-1 默认训练与验证清单为空。需要独立三分实验时，使用 `--oasis1-split-mode train_val_test --datasets-root datasets_alternative`，与外部测试版分开。
- `--dry-run`（也可写 `--check`）只读扫描文件名、已有分组及 OASIS 配对，显示受试者数、序列数、模态和源文件大小。它不解压、不读全量像素，不能证明下载完整。缺模态或分组时会提示。若 M4Raw 只有 ZIP，先解压出上述目录。所选数据集无可用文件或分组冲突时，统一命令在写入前停止。
- `--data-root` 指向包含三个小写目录的父目录，`--datasets-root` 可指向其他数据盘。IXI 与 M4Raw 复制文件，OASIS-1 转换并压缩图像，原始文件保留。留足副本磁盘空间。`--workers` 控制单个数据集内的并行文件数，默认 2。
- 每次导入将本次划分 CSV 和 JSON 报告写入 `runs/organize/public_<时间戳>/`，可通过 `--report-root` 更改父目录。JSON 的 `issues[].row` 对应同次 CSV 行号，表头为第 1 行。失败时返回非零退出码，修复后重跑即可。完成后调用训练的数据集读取器核对清单、资源配对和分组。多个数据集还会联合检查。
- 已登记项会跳过，追加数据时保留已有受试者的分组。同一路径下替换源文件时请用新的输出根目录。不要同时向同一个数据集写入。直接规整入口不会读取或改写旧的 `data/splits/*.csv`，需要保留自定义 CSV 划分时请用下一节的导入命令。

## 从已划分的 CSV 导入

```powershell
& $py -m scripts.data.organize import --name IXI --manifest data/splits/ixi_splits.csv
& $py -m scripts.data.organize import --name M4Raw --manifest data/splits/m4raw_splits.csv
& $py -m scripts.data.organize import --name OASIS-1 --manifest data/splits/oasis1_splits.csv
& $py -m scripts.data.organize import --name pelvic_organs --manifest data/splits/private_pelvic_organs_splits.csv --private --workers 2 --report runs/organize/pelvic_organs.json
```

- CSV 需要 `split,subject_id,modality,format,filepath`，可选 `seg_filepath`。相对路径以 `--source-root` 为准，默认 `data/raw`。支持 NIfTI、Analyze、单序列 DICOM 文件夹及 `h5`、`complex_npy`。导入将 `val` 写到 `valid.txt`，将 `ood_test` 写到 `test.txt` 并在元数据保留来源分组。
- `--private` 或文件名以 `private_` 开头时，对受试者 ID 做稳定散列，主干由受试者、模态和源路径摘要组成。相同患者须在源清单使用相同 ID 和一致的处理方式。跨来源同人异号需事先统一。复制的原始 NIfTI 和 H5 头仍可能含敏感信息，不能把散列视为匿名化。不要提交或共享 `datasets/`、`data/`、`runs/`。
- DICOM 按切片法线排序，跳过明确标为 `PROJECTION IMAGE` 的派生图。检查单序列、方向、行列和间距。像素解码后按物理坐标写 NIfTI，坐标从 LPS 转成 RAS。层位置相对等间距网格的最大坐标偏差超过 0.03 mm 时不自动入库。
- 局部分割只在方向与步长匹配、偏移为整数像素且完整落入原图时放回参考网格。全范围各轴误差上限为 0.02 个体素。其余位置填零，原覆盖范围保存在 `label_extent_xyz`，不能推断覆盖区外都已标注。没有重采样或补造切片。
- 重复导入跳过已登记项，不刷新已有像素。替换同一源路径的内容时，请使用有版本区分的新数据集。对同一来源的重复行，会核对标签网格和像素。失败项只在报告中保留 CSV 行号（表头为第 1 行）与原因，成功项仍可使用。有失败项时命令退出码为 1。

## 手工放入新数据或追加病例

把已转换的文件放入 `imgs/`、`segs/` 或 `kspace/` 后运行以下命令。可只创建有数据的目录。

```powershell
& $py -m scripts.data.organize index --name Example --seed 28
& $py -m scripts.data.organize check --datasets IXI Example
```

已有清单中的患者 ID 和分组优先。未列出的主干默认按 `患者ID_模态_其他信息` 解析，取第一个下划线前的部分作为患者 ID。ID 含下划线或文件名不满足约定时，先手写 txt 指明 ID。新序列沿用已知患者的分组，新患者按固定种子分组，默认目标比例 70% / 15% / 15%。单个新患者默认归入训练组，两个新患者分到训练与验证组。可用 `--new-split test` 将整批新患者留作测试。追加只扩展对应清单，不重排旧行。为精确复跑追加前的实验，应归档当时的清单和数据版本。

`check` 只读核对资源、分组和 ID，按所有选中数据集的同一 ID 检查泄漏，检查先于模态筛选。训练、评测、核验及先导命令均可用 `--datasets 名称1 名称2` 组合数据集。训练需要组合内同时存在训练和验证患者。使用 `--split valid` 或 `--split val` 读取验证组，使用 `--split test` 读取独立测试组。原有 `--manifest` 入口仍按 CSV 协议工作，包括 H5 的既有 RSS 读取方式。

## 在线退化与缓存

- 纯影像的 F 任务在实值幅度图上做有符号 FFT 模拟截频。真实 K 空间先逐线圈截取中心矩形，执行中心化正交逆 FFT，校正缩放后合并为 RSS。HR 也来自全部线圈的完整频带。真实 K 空间不叠加模拟相位，不使用 B。RSS 非线性使 IP-001 的频带投影只是一种模型假设，因此这类数据关闭分量辅助监督及正交上限诊断。
- `--datasets` 训练默认每个任务每张切片在线加入零均值高斯噪声，标准差相对该 LR 切片绝对峰值的比例在 0 至 1% 之间均匀抽样。用 `--noise-max 0` 关闭。旧 CSV 训练默认关闭。可用 `--train-scales 2 4` 每轮逐序列随机选择倍率，或用 `--scale 2 4 --swap-axes` 随机交换横纵倍率。原图和训练块需能被相应倍率整除。`--seed` 控制训练随机序列。
- 验证和测试只用固定 `--scale` 和退化参数，不调用随机增强。评测报告记录参考图及实际 LR 张量摘要，`compare` 会拒绝不同输入的比较。用同一配置、设备和线程数比较各模型。
- 可执行 `& $py -m scripts.data.organize cache --datasets IXI M4Raw`。生成的 `cache/<主干>/imgs/00000.npy` 和可选 `segs/00000.npy` 仅保存干净的二维 HR 与标签。读取时按源文件名、大小和修改时间判断缓存是否有效。真实 K 空间即使有缓存也会读取原复数数据来生成 LR。缓存会额外占用磁盘空间，按需启用。
