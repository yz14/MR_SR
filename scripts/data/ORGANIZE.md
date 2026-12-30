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
