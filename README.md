# MR_SR · MRI 面内超分实验

[IP-001 方案](docs/quick_guides/IP-001_横纵双路径接力_quick_guide.md)研究同一张切片上的横纵恢复顺序。按配置管理训练和验证见 [JSON 实验指南](configs/README.md)。原有训练、评测与数据检查入口 `python -m scripts.sr` 继续可用。[代码地图](docs/atlas/INDEX.md)列出扩展入口。[公共实验约定](docs/05_公共实验设计与先导验证记录.md)见 E01 和 E02。

在浏览器中打开[训练流程](docs/流程.html)或 [IP-001 模型架构](docs/models/IP-001/index.html)，选择实验或载入本地 JSON，即可离线查看增强、设备流转、输入尺寸和模型参数。[页面使用说明](docs/flow/README.md)介绍了如何核对真实训练样本。

## 用一个配置启动实验

首次使用已下载的 IXI、M4Raw 和 OASIS-1，可运行 `python scripts/data/prepare_public.py --dry-run` 预览数量与分组，去掉 `--dry-run` 依次生成三个标准目录。单独处理一个数据集见[服务器公开数据规整](scripts/data/ORGANIZE.md#直接规整公开数据)。

从仓库根目录运行。以下两条命令分别检查 [IP-001 完整配置](configs/IP-001/baseline.json) 和运行 [单层小模型测试](configs/smoke/ip001.json)，需要已规整的 IXI T1 训练集和验证集。训练完整配置时去掉第一条命令的 `--check`。

```powershell
python main.py --config configs/IP-001/baseline.json --check
python main.py --config configs/smoke/ip001.json
```

每次运行创建独立目录，验证结果汇总到 `runs/experiments.csv`。用 `--show` 查看继承、默认值和路径解析后的实际参数。见 [AdamW、余弦退火与在线退化示例](configs/IP-001/adamw_cosine.json) 和 [续训步骤](configs/README.md#从完整轮次继续)。现有 `scripts.sr train --out` 仍按指定目录写出文件。

人工核对时可将 `debug.input_pairs` 设为 6，或运行 `python main.py --config configs/smoke/input_preview.json`。打开运行目录的 `input_preview.html` 对照模型输入、实际增强和 HR。详见[输入预览与读取加速](configs/README.md#核对进入模型的图像)。预览默认关闭。

要查看梯度、参数更新、逐任务损失、轮末预测和模型探针，运行 `python main.py --config configs/smoke/training_debug.json`。在运行目录打开 `debug/predictions/index.html` 切换轮次，查看 `debug/health/epochs.csv` 和 `debug/probes/summary.csv` 对照训练健康与接力增益。诊断默认关闭，详见[训练诊断](configs/README.md#训练诊断)。

需要同时比较训练集、验证集和输入底图时，运行 `python main.py --config configs/IP-001/standard.json`。该配置继承完整基线，保持训练参数和选模方式。先看 `debug/evaluation/summary.csv` 的患者平均指标，再对照 `debug/augmentation/epochs.csv` 的实际增强分布。续训关联见 `lineage.json`。小模型 `training_debug.json` 也可体验这些功能。详见[同口径评估与患者记录](configs/README.md#同口径评估与患者记录)。

要定位哪些层没有更新、哪些损失梯度方向相反、误差集中在哪个频带，运行 `python main.py --config configs/IP-001/deep.json`。该配置包含常规诊断，并增加[模块与梯度深度诊断](configs/README.md#模块与梯度深度诊断)。额外梯度计算在独立 CPU 副本上进行。需要快速验证时用 `configs/smoke/training_debug.json`。

要检查模型能否学会固定的训练样本，运行 `python main.py --config configs/smoke/overfit.json`。查看 `overfit/summary.json` 中的损失降幅和相对底图的 MAE 改善，再打开 `overfit/predictions/index.html` 比较第 0 步与第 250 步。该模式仅使用训练影像，结果与正式验证和实验汇总隔离。详见[固定小样本过拟合](configs/README.md#固定小样本过拟合)。

## 与 GPU 服务器同步

在本地项目根目录运行 [upload_code.py](upload_code.py) 和 [download_results.py](download_results.py)。两个脚本使用系统的 `ssh gpu`，沿用本机 SSH 配置中的跳板机和密钥。服务器项目目录为 `/home/sdyfy/projects/yzhen/MR_SR`。连接常量在 [scripts/server_transfer.py](scripts/server_transfer.py) 顶部。两端只需 Python 3.10 及以上的标准库，服务器使用 `python3`。首次连接前请确认 `ssh gpu` 可以免密登录，主机密钥已受信任。

**首次上传代码和配置**。先看预览中的 `add` 和 `replace`，确认后执行第二条命令。以后只改 Python 时用第三条。

```powershell
python upload_code.py --configs --dry-run
python upload_code.py --configs
python upload_code.py
```

- 读取本地工作区，包括未提交的新源码。默认只上传 `main.py`、`src/**/*.py` 和 `scripts/**/*.py`，保留 `src/data/` 和 `scripts/data/` 中的数据处理源码。两个本地入口及传输助手不写入服务器。根目录的 `data/`、`datasets/`、`runs/`、`docs/`、`tests/`、依赖清单、权重和结果表均不上传。
- `--configs` 额外同步 `configs/` 下的实验 JSON 和 `experiment.schema.json`，会替换服务器上内容不同的同名配置。只在服务器维护的配置请使用单独的文件名。远端独有文件不会被删除，包括本地已删除或改名的旧脚本。
- 上传先收齐并核对全部文件，再逐文件替换。传输中断时不会用半份文件替换旧代码。建议在启动新训练前同步，避免和加载代码的进程交错。同步不会安装依赖、修改设备配置或启动训练。

**下载训练结果**。默认把服务器 `runs/` 的内容放到本地 `runs/from_gpu/`。用 `--dest` 指定其他接收目录。用 `--run` 选择相对于服务器 `runs/` 的子目录，支持实验组、方案和具体运行，下载时保留这段目录层级。

```powershell
python download_results.py --dest "D:\MR_SR_results" --dry-run
python download_results.py --dest "D:\MR_SR_results"
python download_results.py --dest "D:\MR_SR_results" --run IP-001/deep --skip-checkpoints
```

- 最后一条把结果放到 `D:\MR_SR_results\IP-001\deep\`，省略 `.pt`、`.pth`、`.ckpt`。默认包含检查点、CSV、TXT、日志、JSON、图片和 HTML。临时文件（`.tmp`、`.part`）、锁文件及符号链接跳过。训练输出在 `runs/previews/` 时，参数应以 `--run previews/` 开头。
- 已有同名文件内容不同时，默认列出冲突并在写入前退出。确认要更新本地副本后追加 `--overwrite`。不会删除本地独有文件，也不会改动服务器结果。正在训练时结果可能继续变化，建议在本轮写完后重跑。
- 双向按 SHA-256 比较并校验文件，内容相同则跳过。两端 `--dry-run` 仅比较清单及摘要。大目录扫描需要读文件，建议优先指定 `--run`。下载中断后重跑会保留已完成的文件，未完成的文件从头传输。下载结果可能含影像，请保存在合适的本地目录。

## 在本机验证

从仓库根目录打开 PowerShell。本机在 `.venv/smoke` 隔离安装了影像读取与转换依赖，未修改 py314 环境。新机器可在目标 Python 环境用 `python -m pip install -r requirements.txt` 安装训练和测试依赖。下载工具另见[公开样本说明](scripts/download/README.md)。

```powershell
$py = 'D:\miniconda\envs\py314\python.exe'
if (Test-Path .venv/smoke) { $env:PYTHONPATH = "$PWD\.venv\smoke;$env:PYTHONPATH" }
& $py -m pytest -q tests
& $py -m scripts.sr --help
```

## 使用规整数据集

每个数据集独立保存在 `datasets/<名称>/`，按主干名配对影像、分割和复数 K 空间。详见[入库、追加、缓存及退化说明](scripts/data/ORGANIZE.md)。以下示例混合训练公开样本，再单独加载 OASIS-1 的外部测试清单。

```powershell
& $py -m scripts.data.organize check --datasets IXI M4Raw OASIS-1 pelvic_organs liver_mr mra_vessel
& $py -m scripts.sr train --datasets IXI M4Raw --width 4 --depth 1 --patch 16 --central 1 --epochs 2 --out runs/todo2/mix
& $py -m scripts.sr eval --datasets OASIS-1 --split test --central 1 --checkpoint runs/todo2/mix/best.pt --out runs/todo2/external.json
```

## 用原有 CSV 复现 IP-001

单元和端到端测试只构造小型数据。下面用本机公开 IXI T1 的每例中心一层跑通完整链路。示例特意采用极小网络和一次更新，分数只用于排查程序错误。重复使用同一输出目录会替换同名训练文件。

```powershell
$dataArgs = @('--manifest','data/splits/ixi_splits.csv','--modality','T1','--central','1')
$tiny = @('--width','4','--depth','1','--patch','24','--epochs','1','--seed','28')
$run = 'runs/ixi-F'
& $py -m scripts.sr audit @dataArgs --family F --out "$run/audit.json"
& $py -m scripts.sr train @dataArgs @tiny --family F --model plain --out "$run/plain"
& $py -m scripts.sr pilot @dataArgs --baseline "$run/plain/best.pt" --out "$run/budget.json"
& $py -m scripts.sr train @dataArgs @tiny --family F --model ip001 --out "$run/mean"
& $py -m scripts.sr pilot @dataArgs --baseline "$run/plain/best.pt" --relay "$run/mean/best.pt" --block 16 --out "$run/paths.json"
& $py -m scripts.sr train @dataArgs @tiny --family F --model direct --out "$run/direct"
& $py -m scripts.sr train @dataArgs @tiny --family F --model adaptive --init "$run/mean/best.pt" --out "$run/adaptive"
& $py -m scripts.sr eval @dataArgs --checkpoint "$run/direct/best.pt" --out "$run/direct.json"
& $py -m scripts.sr eval @dataArgs --checkpoint "$run/mean/best.pt" --out "$run/mean.json"
& $py -m scripts.sr compare --reference "$run/direct.json" --candidate "$run/mean.json" --out "$run/paired.json"
```

**先导决策。** 正式研究先看 `budget.json` 的 `q` 和 `ceiling_db`。这是保持其余三分量误差固定、完全修正角区时的全视野上限。若上限很小，先比较普通网络加单轴样本的收益。再看 `paths.json` 中两条单路径、等权、当前模型与逐块择优的 PSNR，以及横后纵胜出的块占比。择优只在 `val` 用真实角区比较每块误差，遇平局选横后纵，拼接后再投影。它只描述参考答案可揭示的互补性。两路同错时可停在单路径或直接预测。确有互补时再用等权权重初始化 `adaptive`，并在对照中计入前一阶段的训练预算。

## 数据与坐标

- [划分脚本](scripts/data/README.md)生成 CSV，必备列为 `dataset,split,subject_id,modality,site,format,filepath`。相对路径基于 `--root`，默认 `data/raw`。按 `dataset + subject_id` 检查全表后再筛序列，同源文件路径不可重复。请在建表阶段统一同一患者历次检查的标识，跨数据集重复导出需预先核对。训练需要 `train` 和 `val`，最终评测显式传 `--split test` 或 `--split ood_test`。本地 IXI 样本没有独立测试组。
- `nifti` 和 `analyze` 保留原始面内轴，数组从 X,Y,Z 转成 S,H,W。`dicom_dir` 读取单个序列的单帧灰度 DICOM，沿切片法线排序。DICOM 行距、列距转换为内部的 dx、dy。`npy` 支持 H,W 或 S,H,W。`h5` 使用 `reconstruction_rss`。后两种默认单位网格。未知单位和方向可查输出元数据。多线圈复数处理另见已有的 `src/data/degradation.py`。
- `audit` 输出网格、面内间距、视野、可用的方向与采集矩阵信息，并检查中央切片的升网格误差。采集矩阵与导出分辨率的关系、重复插值、运动和实际可辨细节仍需结合协议和影像复核。影像、清单和逐例报告留在忽略目录 `data/` 和 `runs/`。散列键仅用于配对，报告仍应按敏感数据管理。
- `--scale SX SY` 默认为 2 2，分别沿列和行，要求宽、高能被对应整数倍率整除。F 保留每个退化轴上 `2 × 倍率 × |频率索引| < 轴长` 的频率，保持正负号，零起点抽取。升网格先插零、再过同一低通并乘两轴倍率之积。B 按不重叠块平均并按块展开，采样中心偏移为 `((SX-1)/2, (SY-1)/2)` 个高清像素。倍率为 1 的轴完整保留。
- 每个序列由低清图最大绝对值统一缩放，参考图沿用相同尺度。先在整张切片上退化、升网格并生成监督分量，再按采样起点对齐裁块。可选 `--patch` 节省训练显存，F 的网络内部投影此时使用训练块的周期边界。正式验证、推理和先导诊断始终使用完整面内网格。去掉 `--central` 即处理所有层。

## 模型与训练

| `--model` | 用途 |
| --- | --- |
| `plain` | 带采样条件的普通残差网络，一次前向 |
| `direct` | 与等权接力同宽、同参数量。双轴使用原向、转置及各自的水平镜像，共享同一网络独立预测四份残差，变换回原方向后平均。单轴调用一次 |
| `three` | 共享特征、三个独立读出通道，分别投影到两条带和角区 |
| `xy`、`yx` | 都保留第一步两条带，第二步只执行指定顺序 |
| `ip001` | 双路径等权。两条路径各自投影到角区，混合后再投影 |
| `adaptive` | 根据有符号分歧、绝对分歧与局部梯度学习权重。融合头初始化为等权 |
| `haar`、`progressive` | 单层正交 Haar 系数残差和不分方向的四步残差细化。均为本地轻量对照，Haar 要求偶数边长 |

各模型共用同一划分、采样和批次顺序。默认每批对同一组切片生成横、纵、双轴三个任务，依次累积梯度后更新一次，`--dual-only` 可关掉单轴增强。模型只接收底图、采样条件和目标像素间距。训练使用最终图 L1 加可用分量 L1 的平均值乘 `--auxiliary`（默认 0.1，可设 0）。默认使用 Adam，固定学习率 0.0001。`training.json` 保存逐轮记录，按验证患者平均前景 NRMSE 选出的权重和对应报告分别在 `best.pt` 和 `validation.json` 中。`best.pt` 用于推理或融合初始化。JSON 入口默认另存包含优化器和随机状态的 `last.pt`，可从完整轮次续训。

## 冻结评测与推理

以下命令接续上面的 PowerShell 会话。匹配 B 实验请换用独立的输出目录并将训练及核验中的 `--family F` 改为 `--family B`。评测默认继承检查点的退化和倍率。省去检查点可评测无训练的升网格底图。

```powershell
$ckpt = "$run/mean/best.pt"
& $py -m scripts.sr eval @dataArgs --family F --out "$run/lift.json"
& $py -m scripts.sr eval @dataArgs --checkpoint $ckpt --scale 2 4 --out "$run/x2y4.json"
& $py -m scripts.sr eval @dataArgs --checkpoint $ckpt --scale 4 2 --out "$run/x4y2.json"
& $py -m scripts.sr eval @dataArgs --checkpoint $ckpt --family M --phase 1 --out "$run/m-hard.json"
& $py -m scripts.sr eval @dataArgs --checkpoint $ckpt --family M --phase 1 --unconstrained --out "$run/m-free.json"
& $py -m scripts.sr probe --checkpoint $ckpt --pixel-mm 0.6 --out "$run/probe.json"
```

- M 在实值图上施加指定振幅的平滑正弦相位（默认零相位），复数截频后取模。两次测试均使用 F 式升网格。`--unconstrained` 旁路模型内部的所有残差投影。M 不计算正交误差上限。该模拟不能替代实采复数验证。
- `eval` 在每个序列上汇总前景 NRMSE、全图与前景 PSNR、全图 SSIM，并在 F/B 下另报角区与已知区 RMSE。前景固定为参考绝对值大于该序列峰值的 5%，PSNR 动态范围为归一化后的 1，SSIM 为 11×11 高斯窗、标准差 1.5、有效中心。患者内先平均序列，再让各患者等权。耗时包括读入、退化、变换、推理及回传，不含指标计算。比较耗时需固定硬件、线程、批量与处理层数。
- `compare` 核对划分、退化和对应参考数据，输出每位患者的前景 NRMSE 差值（候选减对照，负值为改善）、改善与退步人数以及患者级 2,000 次配对重采样的 95% 区间。只有一人时区间为空。仅接受两个 `eval` 报告。
- `probe` 使用固定 96×96 人工结构，报告斜边 10%–90% 宽度、中点偏移与过冲，拐角及斜线局部 RMSE，以及亮暗线对检出率。以半对比度为检出阈值，线中心容差为一个像素。人工探针、开发诊断与独立测试分别解释。
- 仅有真实低清数组时，用 `& $py -m scripts.sr infer --checkpoint $ckpt --input data/lr.npy --spacing 0.6 0.6 --out "$run/sr.npy"`。间距参数为**目标**网格的 dx、dy。输出 float32 数组，层数和强度单位不变。模拟实验不能用于推断实际扫描提速或临床有效性。
