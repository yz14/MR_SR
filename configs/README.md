# 用 JSON 管理实验

一个方案放在一个目录中，每个实验选一个 JSON，每次执行都单独保存结果。以下命令从项目根目录运行。

## 第一次使用

新环境先执行 `python -m pip install -r requirements.txt`。本机 PowerShell 可以直接用下列命令。新入口优先使用当前解释器已有的包，并在项目存在 `.venv/smoke` 时补充这个影像读取依赖目录。

```powershell
$py = 'D:\miniconda\envs\py314\python.exe'
& $py main.py --config configs/IP-001/baseline.json --show
& $py main.py --config configs/IP-001/baseline.json --check
& $py main.py --config configs/smoke/ip001.json
```

| 命令 | 行为 |
|---|---|
| `--show` | 输出完整有效 JSON，不读取数据或初始化设备 |
| `--check` | 检查设备、分组、网络、优化器、调度器和初始化或续训权重。每个训练及验证序列读取中央一层，核对网格、倍率和截止比例范围端点。用所选精度执行小型合成数据的前向与反向，不更新参数或创建运行目录 |
| 仅指定 `--config` | 训练并逐轮验证，自动保存快照和汇总。省去额外的逐例预检，实际训练仍执行原有校验 |

预检不估计完整训练的显存占用，也无法发现只出现在其他切片上的数据问题。小模型测试只验证程序能跑通。正式实验请根据数据量、硬件和比较方案设定训练预算。

## 选择实验

| 配置 | 用途 |
|---|---|
| [IP-001/baseline.json](IP-001/baseline.json) | 完整示例。IXI T1，F 双轴 ×2，原始面内尺寸，64 × 64 训练窗口，默认宽度 32、深度 4，CPU 运行 1 个 epoch |
| [IP-001/standard.json](IP-001/standard.json) | 沿用完整基线的模型、训练预算和选模规则，打开训练健康、预测图、探针、Train Eval、底图对照、患者明细、增强统计和续训溯源。保留一份 Python 源码快照 |
| [IP-001/b14.json](IP-001/b14.json) | M4Raw T1，整例验证打开 [B14 推理组合](#ip-001-整例推理)，批量 8。引用服务器上频带 L1 对应的冻结校正器。此文件是训练配置示例，单独运行时请先使用 `--show` 或 `--check` |
| [IP-001/deep.json](IP-001/deep.json) | 直接继承基线，开启 standard 的各项记录，并增加内部激活、模块更新、梯度冲突和验证深度探针。适合排查训练瓶颈 |
| [IP-001/no_auxiliary.json](IP-001/no_auxiliary.json) | 沿用基准设置，关闭分量辅助损失 |
| [IP-001/no_noise.json](IP-001/no_noise.json) | 沿用基准设置，关闭 LR 训练噪声 |
| [IP-001/scale4.json](IP-001/scale4.json) | 固定双轴 ×4 |
| [IP-001/adamw_cosine.json](IP-001/adamw_cosine.json) | 多参数用法示例。5 × 5 主干卷积、随机截频、概率加噪、梯度裁剪、AdamW 和 10 轮余弦退火，每 5 轮留档。多项同时变化，不适合单因素对照 |
| [baselines/direct.json](baselines/direct.json) | 跨目录继承 IP-001 的数据和训练预算，换用 Direct 模型，仅监督最终图像 |
| [smoke/ip001.json](smoke/ip001.json) | 每例仅取中央 1 层，训练块 16 × 16，宽度 4、深度 1 |
| [smoke/input_preview.json](smoke/input_preview.json) | 在 IXI T1 上训练小模型 1 轮。每例取中央 3 层，整图输入，示例强制左右翻转，随机旋转、截频、加噪，输出 6 对图像到 `runs/previews` 下的独立目录 |
| [smoke/training_debug.json](smoke/training_debug.json) | 在 IXI T1 上训练小模型 3 轮，验证常规与深度诊断。当步采集模块数据，每轮输出固定预测、梯度对照、验证探针和续训快照 |
| [smoke/overfit.json](smoke/overfit.json) | 单独用 IXI T1 的 1 个训练序列、中央 3 层和固定 64 × 64 窗口跑 250 步，检查 IP-001 是否能学会同一小组输入 |

例如 `configs/IP-001/scale4.json` 只改变倍率及实验标识。

```json
{
  "$schema": "../experiment.schema.json",
  "extends": "baseline.json",
  "experiment": {
    "name": "scale4",
    "description": "IXI T1 双轴 ×4"
  },
  "degradation": { "scale": [4, 4] }
}
```

启动时运行 `python main.py --config configs/IP-001/scale4.json`。在 IDE 中，脚本选仓库根目录的 `main.py`，参数填写 `--config configs/IP-001/scale4.json`，工作目录选仓库根目录。

### 继承与路径

- `--config` 相对于当前工作目录。`extends` 相对于当前 JSON 所在目录，父配置必须可以独立使用，禁止多层继承。对象按字段递归合并，列表整个替换，显式的 `0`、`false`、`null` 覆盖原值。合并后应用默认值。
- 更换 `scheduler.name` 时替换整个调度器对象，避免混入原调度器专有字段。使用同一调度器时可只覆盖其中一个参数。
- 数据目录、清单、初始化权重、续训快照、输出目录的相对路径均基于仓库根目录。也可写绝对路径。Windows 的 JSON 路径可用正斜杠，如 `D:/datasets`。编辑器读取本地 [JSON Schema](experiment.schema.json)，程序自行严格校验，无需联网。
- 可调参数以 [完整示例](IP-001/baseline.json) 为准。重复键、未知键、无效模型、错误类型、非有限数或不兼容的设置都会报错。建议改过数据集、随机倍率、网络或初始化权重后执行一次 `--check`。

## 参数速查

| 分组 | 调整方法 |
|---|---|
| `experiment` | `mode` 默认 `train`，设为 `overfit` 可单独测试小样本。`group` 和 `name` 是目录名，必填。`seed` 默认 28，控制 PyTorch、独立采样生成器、Python 和 NumPy 的随机状态。`description` 记录目的，`output_root` 默认 `runs` |
| `runtime` | `device` 可设 `cpu` 或 `cuda:0` 等，`threads` 控制 PyTorch CPU 线程数。默认 FP32，`mixed_precision` 和 `deterministic` 均关闭 |
| `data` | 在 `datasets_root` 下按 `datasets` 的顺序合并已规整的数据集，如 `["IXI", "M4Raw"]`。混合模态时注意将 `modality` 设为 `null` 或所需序列。旧版 CSV 入口设置 `datasets: []`、`manifest` 和 `root`。`central_slices: null` 使用全部切片 |
| `preprocessing` | `patch_size: null` 训练整图，否则先整图退化和升网格，再同窗裁块。块边长需与每个训练倍率对齐。验证始终使用原生整图 |
| `degradation` | `family` 选 F 或 B，`scale` 顺序为 [横向, 纵向]。验证固定使用该倍率。训练可用 `random_scales: [2, 4]` 每例随机选一个等向倍率，或用 `swap_axes: true` 随机交换非等向倍率。两项互斥 |
| `augmentation` | `noise_probability` 是每个任务、每张 LR 切片独立加噪的概率。默认 1，设 0 关闭。强度由 `noise_min`、`noise_max` 控制 |
| `model` | `name` 来自 [模型注册表](../src/models/__init__.py)。`params` 中 `width` 是通道数，`depth` 是残差块数，`kernel_size` 控制 Restorer 首尾及块内卷积的奇数核边长，步长 1、对称填充。`residual_scale` 只缩放块内残差分支。门控头保持原结构 |
| `training` | `epochs` 为总轮数，`batch_size` 为同一序列每批切片数。`tasks` 选 `["x", "y", "xy"]` 等权训练或 `["xy"]` 只训练双轴。`gradient_clip` 默认 null，正数表示全局梯度 L2 范数上限 |
| `loss` | 主损失沿用重建 L1，`auxiliary` 为可用分量 L1 均值的权重，0 关闭。真实复数 K 空间的序列仅使用重建损失 |
| `optimizer`、`scheduler` | 默认 Adam、初始学习率 0.0001、固定学习率。调度器在每轮验证后更新 |
| `checkpoint` | 默认导出最佳权重并保留最近一轮完整状态。可指定留档间隔与续训来源 |
| `debug` | `input_pairs` 控制首次训练输入核对，取 0 到 64。`health`、`prediction_preview` 和 `model_probes` 分别控制健康监测、预测图和模型探针。`train_eval`、`evaluation`、`augmentation_stats`、`lineage` 见下文。各项诊断默认关闭 |
| `overfit` | 仅 `experiment.mode` 为 `overfit` 时生效。`cases`、`slices_per_case`、`steps`、`interval_steps` 分别控制序列数、每例中央层数、总更新步数和输出间隔 |

### 核对进入模型的图像

在已有配置中将 `debug.input_pairs` 改为 6，或从项目根目录运行小模型示例。

```powershell
python main.py --config configs/smoke/input_preview.json
```

打开控制台打印的运行目录中的 **`input_preview.html`**。预览来自真实训练过程，会正常更新模型。仅执行 `--check` 不生成文件。

- 每列上排为传给模型的底图，已经完成整图退化、LR 加噪、归一化、升网格和可选裁块。下排为计算重建损失时同尺度、同窗口的 HR。两张图共用显示范围。可切换原始大小，或展开 4 倍绝对差，检查位置、边缘和噪声。差图比较输入和 HR，不代表预测误差。
- 列头显示实际任务、倍率、几何变化、截止比例、加噪强度与窗口。例号对应训练清单中的顺序，从 1 开始。层号使用原序列的零基索引。配套 `input_preview.json` 记录步号、间距、LR 和模型输入尺寸、加噪前强度单位下的 σ、归一化尺度和显示范围。
- 每次启动仅记录首个实际训练轮次，续训从恢复后的第一轮取样。首批结束即可查看，名额填满时更新，轮末刷新为最终随机样本。三任务且名额至少 3 时均分名额，余数随机分配。各任务在遍历中独立随机保留样本，样本不足时只展示实际数量。
- 抽样使用独立随机数，不重跑增强。只有被选中的图像会额外复制到 CPU。预览会增加同步、编码和写盘耗时，测速时关闭。文件嵌入真实图像，虽未写入患者姓名或源路径，仍需与原始数据同等保管。

### 训练诊断

在现有实验的 `debug` 组内启用以下设置，其他参数可以省略。完整字段见 [IP-001 基线](IP-001/baseline.json)。`--check` 仍只做预检。

```json
{
  "debug": {
    "health": { "enabled": true },
    "prediction_preview": { "enabled": true },
    "model_probes": { "enabled": true, "interval_epochs": 5, "samples": 6 }
  }
}
```

**健康监测**输出到本次运行的 `debug/health/`。先看 `epochs.csv` 中的损失、梯度、裁剪比例和跳步次数，再到 `steps.csv` 和 `modules.csv` 定位批次与模块。

| 设置或文件 | 说明 |
|---|---|
| `interval_steps` | 默认 20。每轮首批和每 N 批记录详细统计。参数更新抽查和 AMP 跳步也会写入批次表。非有限值检查、全局梯度、裁剪、跳步及损失汇总覆盖所有训练批次 |
| `module_gradients` | 默认 true。按参数直接所属模块列出 L2 范数、缺失梯度和全零梯度的参数名。硬投影可消除卷积偏置产生的常数响应，单个零梯度不能证明模块失效 |
| `parameter_updates`、`update_interval_steps` | 默认 true 和 100。每轮首批及每 N 批临时复制可训练参数，计算更新量 L2 范数除以更新前参数 L2 范数加 1e-12。轮均值排除 AMP 跳步。大模型显存紧张时可关闭 |
| `loss_breakdown` | 默认 true。输出各任务在等权折算前的总损失、重建项、辅助均值和可用分量。按实际批内切片数累积，末批不会被放大 |
| `warnings.jsonl` | 发现非有限损失、计算图断开、非 AMP 非有限梯度或更新后非有限参数时记录并中止。FP16 溢出交给动态缩放处理。连续 3 次检查发现模块不活跃、零更新、零梯度、输出不变或连续跳步时提示。至少 3 次有效裁剪检查且比例超过 80% 时提示。提醒只供排查，不改变学习率、裁剪或选模 |

梯度统计在一批的所有任务完成反传后读取，FP16 先反缩放，再统计，再裁剪。批次表的 `grad_missing`、`grad_zero`、`grad_nonfinite` 按参数张量计数，轮表为各批计数之和。输出统计使用训练中实际的归一化图像，各任务等权。改善率 `improvement = 1 − prediction_mae / input_mae`，正数表示误差减小，基线误差为零时留空。

以 `loss_xy_c1` 为例，它只统计双轴任务的第一条接力分量。无监督分量留空，包括 RSS 输入、关闭辅助权重和只返回最终图像的模型。`loss_auxiliary` 仅在有辅助目标的任务切片上平均。`loss_auxiliary_weighted` 计入权重并按所有任务切片分摊，有辅助监督时与 `loss_reconstruction` 相加应在浮点误差内还原 `loss_total`。正式训练损失和选模记录仍从 `training.json` 读取。

**轮末预测**输出到 `debug/predictions/`。打开 `index.html` 切换已导出的轮次，也可直接打开 `train/epoch_0001.png` 和 `val/epoch_0001.png`。五行依次为升网格输入底图、轮末预测、HR、输入绝对误差和预测绝对误差。

- `interval_epochs` 默认 1。每次启动的首个实际训练轮次、每 N 轮和最后一轮导出。训练与验证各取最多 6 张，`train_samples` 和 `val_samples` 可分别设为 0 到 64，0 表示关闭该组。启用预览时至少保留一组。
- `fixed_samples` 默认 true。Train 从首次实际训练中独立抽样，保留真实裁块、噪声、几何、倍率、截止、间距和对应 HR，按轮末权重以 eval 模式和 FP32 重新前向。Val 在有序验证切片上用固定随机流抽样，直接复用本轮验证的输入和预测，无额外验证前向。设为 false 时每个导出轮次重新抽样。
- `show_error_maps` 默认 true，`error_multiplier` 默认 4。每列灰度范围由输入和 HR 确定，预测沿用该范围，两行误差用相同色阶。图片只用于观察。逐列 PSNR 在显示裁剪之前按归一化切片、单位动态范围计算，不参与选模。
- `save_png` 和 `save_html` 默认 true，至少开启一个。仅保存 HTML 时图像嵌入各轮页面。每轮的 `epoch_*.json` 保存指标，固定样本的元数据写入 `samples.json`，重新抽样时随各轮 JSON 保存。
- 续训从原快照所在目录的 `debug/predictions/train_samples.pt` 读取固定训练输入。文件缺失或采样数、训练签名不匹配时会提示并重新留样，`train_source_epoch` 记录实际来源轮次。训练快照和推理权重不包含预览图像。新运行只写本次的诊断记录。
- 监测可在续训时开关。图像和缓存仅在本地使用，按源影像权限保管。统计、CPU 传输、额外训练样本推理和编码都会增加耗时，性能对比时关闭诊断。

### 模型探针

只需在正式训练的 `debug.model_probes` 下设 `enabled: true`。每次选取至多 `samples` 张验证整图（默认 6，范围 1 到 64），在第 1 轮、每隔 `interval_epochs` 轮及末轮记录。复用正常验证的前向结果，只将选中切片的副本传到 CPU。固定种子与数据次序下，抽到的切片跨轮次和续训保持一致。验证预览使用固定样本且数量相同时，`sample` 对应图中的列号。

先读 `debug/probes/summary.csv` 看趋势，再查 `metrics.csv` 的单层指标。汇总对抽中的切片按 `image` 和 `kspace` 分开取算术平均。误差在实际 LR 归一化尺度上计算，PSNR 取单位动态范围。相对改善均为 `1 − 新误差 / 参照误差`，大于 0 表示改善。参照为 0 时比值留空。探针不参与反向传播、调度和选模。

| 想回答的问题 | 重点看哪些列 |
|---|---|
| 最终结果优于升网格底图吗？ | `base_rmse` 对比 `sr_rmse`，结合 `rmse_improvement`、`psnr_gain_db`。所有模型均提供。该底图就是实际输入，`residual_rms` 是预测相对输入的改变量 |
| 横纵和角频带是否学到了信号？ | IP-001 用 `u_rms`、`v_rms`、`corner_rms` 对照各自的 `target_*_rms`，并查 `*_rmse`。两条接力的 `c1_rmse`、`c2_rmse` 共用角频带真值 |
| 接力和融合是否有用？ | `uv_rmse` 是底图 + u + v 的误差。分别加 c1、c2 得 `xy_rmse`、`yx_rmse`。等权再投影得 `equal_rmse`。实际输出相对 uv 和较好单路的改善分别是 `corner_improvement`、`fusion_improvement`。后者按逐层较好单路比较 |
| 两路是否存在差异？ | `path_difference_rms` 衡量 c1 与 c2 的距离，`weight_mean`、`weight_std` 描述 c1 权重。等权版本应为 0.5 和 0。单路模型的缺失分支留空 |
| 硬投影是否保持已知频带？ | `constraint_rms` 是对 SR − 底图施加已知子空间投影后的 RMS。线性 F 或 B 整图应接近 0。复数 K 空间经 RSS 合成后无对应线性真值，约束、真值分量和分量误差留空，仍可查看预测分量幅度和图像误差 |

### 模块与梯度深度诊断

四组开关互相独立，均不要求开启 `health`，在 `baseline.json` 和 `standard.json` 中默认关闭。可直接运行以下命令，也可只在自己的 JSON 中将需要的 `debug` 子项设为 `{"enabled": true}`。

```powershell
python main.py --config configs/IP-001/deep.json --check
python main.py --config configs/IP-001/deep.json
```

在 VS Code 中先看各目录下的 `summary.csv`。再按轮次、步号或任务定位明细。激活和更新来自实际训练，梯度冲突来自固定训练样本，深度探针来自验证整图。三种来源不能逐行配对。

| 想查什么 | 开关与明细（运行目录下） | 读取方法 |
|---|---|---|
| 共享网络哪次调用出现异常 | `debug.activations` → `debug/activations/metrics.csv` | 按 `task`、`branch` 和 `module` 比较 `rms`、`zero_fraction`、`constant_channels`。数值异常另写 `nonfinite.csv` |
| 梯度是否转化为参数变化 | `debug.module_updates` → `debug/module_updates/metrics.csv` | 比较 `grad_norm` 与 `relative_update`。先检查 `amp_skipped`、`grad_missing` 和 `grad_zero` |
| 哪些目标互相牵制 | `debug.gradient_conflict` → `debug/gradient_conflict/pairs.csv` | 对照 `cosine`、两侧梯度范数和 `objectives.csv` 中的损失值。只有一个目标时仅输出目标表和汇总 |
| 继续优化角带或融合的空间有多大 | `debug.deep_probes` → `debug/deep_probes/metrics.csv` | 先查 `corner_error_fraction` 和 `corner_ceiling_db`，再对照两条接力路径的误差相关性及择优增益 |

**实际训练步**。激活和更新分别按各自的 `interval_steps` 在每轮首步和每 N 步采集，默认 100。过拟合按绝对步号采集。两组的 `modules` 都是相对模型根节点的完整模块名列表，默认 `["*"]`。支持通配符。例如 IP-001 默认主干用 `["shared.0","shared.1","shared.5"]` 查入口卷积、第一个残差块和出口卷积。预检会检查每组是否至少命中一个可记录模块。

- 激活对每次前向取批内前 `samples` 层，默认 1。IP-001 的 xy 任务按次序标记 `u / v / c1 / c2`，单路方案仅标实际调用。记录模块自身的输出，Restorer 返回值尚未经过外部投影。总体标准差和通道方差均按总体计算，通道方差沿批和空间维统计。输入 RMS 取首个张量参数，残差块的 `residual_to_input` 为 RMS(输出 − 输入) / RMS(输入)。只传回统计量，未保存特征图。
- 更新以可训练参数为准，父模块包括子模块，行间有重叠，不能直接求和。`grad_norm` 为所有任务累积后、AMP 反缩放后、裁剪前的 L2 范数。`weight_norm` 为步前参数范数。`update_norm` 是真实步后与步前之差的 L2 范数，包含动量和权重衰减影响。`relative_update` 是后两者的比值（更新量 / 步前参数），AMP 跳步或步前范数为零时留空。采样步需要暂存选中的参数副本，可缩小模块范围。

**梯度冲突**。第 1 轮、每 `interval_epochs` 轮（默认 5）和末轮，使用更新后的独立 CPU FP32 模型副本，在 eval 模式计算梯度。过拟合改为首步、每 `interval_steps` 步（默认 25）和末步。额外反向只在副本上执行，耗时计入本次运行。固定使用首个训练序列在 `central_slices` 范围内的中央 `samples` 层（默认 1），沿用整例 LR 尺度、整图升网格与分解，再取对齐中央块。无随机增强。训练强制旋转时保持该方向。随机倍率取列表首项，随机截止取区间中点，轴交换取原方向。表中 `sx/sy` 是 xy 网格。

- `kind=task` 比较实际启用的 x、y、xy 总损失梯度。`kind=loss` 对比重建与带系数的辅助损失，`task=all` 先按训练权重合并各任务的梯度。`include_components=true` 再比较同一任务内各原始分量 L1 梯度。无辅助监督、单任务或缺少分支时，只生成可用对照。
- 余弦只在两边都参与求导的参数张量上计算。负值表示该样本上方向相反，需要结合多轮趋势和范数判断。无共同参数、零范数或非有限值会在 `status` 标明原因，余弦留空。结果仅描述固定样本，不能直接代表在线增强批次。

**验证深度探针**。独立设置 `interval_epochs`（默认 5）与 `samples`（默认 6），沿用普通探针的首轮、末轮及定期抽样规则。复用同一次验证前向，按来源对切片统计取均值。过拟合模式自动关闭。固定样本上的分析不进入选模和调度。

- `residual_rms_ratio`、`residual_cosine` 和 `residual_correlation` 对照 SR − 底图与 HR − 底图，依次为幅度比、余弦和 Pearson 相关系数。IP-001 另对照 u、v、c1、c2 及融合角带与各自的真值。没有分量真值的 RSS 只保留图像级分析。
- 对 F/B 整图将 SR − HR 的平方误差按已知、横向、纵向和角带正交分解。若某带占比为 q，单独消除该带误差的理论 PSNR 增益为 −10 log₁₀(1 − q) dB。总误差为零时占比及上限留空，q 为 1 时理论值为无穷大。
- `path_error_correlation` 比较两路角带误差。`best_path_gain_db` 以实际融合为参照，正数表示逐层挑较好单路可以改善。`oracle_gain_db` 按 `oracle_block`（默认 8 像素）分块，用角带真值挑均方误差较小的一路，再重新投影并比较完整 SR。`oracle_c1_fraction` 按块计数，含边缘小块。该实验使用真值，只作融合潜力参考，不保证最优，也不用于推理。零范数、零误差导致无法计算的实测比值留空。

启用 `debug.lineage` 后，四组摘要随已有诊断按快照边界合入 `debug/history/`。逐模块和逐切片明细仍保存于对应运行目录。

### 同口径评估与患者记录

直接使用 [standard.json](IP-001/standard.json) 可以启用常规诊断。这个配置只依赖 [baseline.json](IP-001/baseline.json)，保留基线的训练轮数、学习率、模型参数与留档策略。在自己的实验上也可以只加所需字段。以下命令先预检完整模型，再用小模型验证输出。

```powershell
python main.py --config configs/IP-001/standard.json --check
python main.py --config configs/smoke/training_debug.json
```

```json
{
  "debug": {
    "train_eval": { "enabled": true, "patients": 4, "interval_epochs": 1 },
    "evaluation": { "baseline": true, "per_patient": true },
    "augmentation_stats": { "enabled": true, "save_windows": true, "low_foreground_fraction": 0.01 },
    "lineage": { "enabled": true, "snapshot_source": true }
  }
}
```

**先读 `debug/evaluation/summary.csv`**。同一轮的 `train_eval` 与 `val` 使用相同的固定倍率和截止、归一化、整图输入、FP32 轮末权重及评价函数。都遵循 `data.central_slices`。只用正式验证的患者平均前景 NRMSE 选模及驱动 Plateau，诊断不改变原有 `training.json` 与 `validation.json` 的统计方式。

- `train_eval.enabled` 开启额外的训练集评估。按实验种子与患者标识摘要稳定排序，选前 `patients` 位，默认至多 4 位，设为 `null` 选全部。入选患者的各序列都参加，名单写入 `train_selection.csv`。第 1 轮、每隔 `interval_epochs` 轮及最后一轮执行。无翻转、旋转、噪声、随机倍率或裁块。与轮末训练预览不同，后者使用真实增强后的输入。仅训练序列可能遇到固定网格不兼容、SSIM 尺寸不足、无前景等情况，跳过的原因写入 `excluded.csv`。整组不可评估时不伪造分数。
- `evaluation.baseline` 记录所有验证序列及已开启的 Train Eval 序列的实际升网格输入。每个运行段在首次评估时，直接从模型前向输入取底图，只缓存指标和输入标识。后续轮次核对参考图、LR 摘要及网格。逐序列基准在 `baseline.csv`。模型预测复用正常验证结果，无额外验证前向。
- `evaluation.per_patient` 保留每轮 `patients.csv` 和 `sequences.csv`。同一患者内先对序列求平均，再给每位患者相同权重。用 `epoch`、`split` 和 `subject` 关联两表。序列表还记录数据集、模态、数据来源、序号、实际使用层数、起始层、网格、spacing、倍率、截止、归一化尺度和图像摘要。患者标识采用与正式评估一致的摘要，数据文件名不会写入新表。
- 三个开关可以单独使用。任一开启均保留正式验证汇总。验证覆盖全部验证序列，与 `model_probes.samples` 无关。Train Eval 抽样范围由患者数决定，不涉及测试集。

| 指标列 | 解释 |
|---|---|
| `fg_nrmse`、`psnr_db`、`ssim`、`mae`、`fg_psnr_db` | 预测在归一化全序列上的指标，与训练中的增强窗口损失分开。PSNR 使用单位动态范围，MAE 使用全图像素 |
| `known_rmse`、`corner_rmse` | 线性 F、B 的已知区域和角频带误差。复数 K 空间经 RSS 后不适用，混合汇总只保留共同指标 |
| `base_*`、`delta_*` | 底图分数，以及预测减底图的差。NRMSE 和 MAE 负差为改善，PSNR 和 SSIM 正差为改善 |
| `fg_nrmse_improvement` | 1 − 预测 / 底图，正值为改善。底图误差为零时留空。汇总行使用两组患者均值计算 |
| `improved`、`worse`、`tied` | 根据每位患者的前景 NRMSE 与底图比较计数。另有相对改善率中位数、差值中位数和最佳、最差差值及患者标识。未开底图对照时留空 |

### 实际增强分布

`debug.augmentation_stats.enabled` 直接统计进入训练的 HR、LR 和模型底图，沿用原有随机抽样和处理结果。记录在 `debug/augmentation/`。

| 文件 | 查看方式 |
|---|---|
| `epochs.csv` | 每轮按任务分组。选 `scope=all` 看总体，选 `scope=source` 按数据集、模态和影像来源拆分。两种范围不要相加。几何变换率以序列为分母，噪声和低前景比例以切片为分母 |
| `sequences.csv` | 每个序列每个任务一行。包含翻转、旋转、变换后尺寸及间距、整例倍率 `sx/sy`、实际任务倍率 `task_sx/task_sy`、截止、尺度、噪声和强度统计。原始复数序列不进行图像几何增强 |
| `windows.csv` | 每张训练切片一行，提供轮次、批次、例号、原层号、窗口、前景占比和各任务实际噪声参数。横纵和双轴共用一个窗口。整图的起点留空。长实验可设置 `save_windows: false` 仅保存前两张表 |

`hr_*` 和 `lr_*` 强度统计使用归一化前的 HR 和训练加噪后的 LR，`input_*` 使用实际归一化、升网格和裁块后的底图。最小值、最大值、均值和总体标准差覆盖所有像素。P01、P50、P99 为等间距采样估计，每序列每种图像通常至多 65,536 像素，每层最少保留一个。实际采样数见 `*_quantile_pixels`。输入质量在相同尺度和窗口比较，按像素汇总 MAE 和 MSE 后计算 PSNR。

`nonzero_level` 统计相对噪声参数大于零的层数，`noisy` 统计实际标准差大于零的层数。纯黑 LR 即使抽中加噪也可能仍为零。前景为绝对强度高于本例 HR 峰值 5% 的像素。`blank_slices` 是整层无前景，`empty_windows` 是窗口无前景，`low_foreground_fraction` 默认把前景占比不超过 1% 的窗口计入低前景。

### 续训溯源与历史关联

`debug.lineage.enabled` 面向 JSON 管理入口，可用于正式训练和独立过拟合。开启后根目录的 `lineage.json` 记录运行 ID、阶段范围、来源快照及 SHA-256、有效配置差异、Git 版本和源码摘要。正式训练按轮次，过拟合按更新步数。启用 `snapshot_source` 时同时生成 `source.zip`，只归档项目的 `main.py` 和 `src/` 下的 Python 源文件。完整快照本身保持原格式。

续训成功结束后，`debug/history/` 按 `run_id` 联接已有的健康监测、模型探针、同口径评估及增强汇总，过拟合则联接步级指标和健康记录。若从已跑 10 轮的第 3 轮快照开始分支，只继承前 3 轮。每次运行的逐例明细和图像仍存于自己的目录，路径见 `segments`。请保留父实验目录。父记录缺失、摘要不匹配或旧版本没有溯源文件时，仍按原快照校验规则续训，记录警告并省略无法核对的诊断历史。初始化主干只记录来源，不继承历史。

额外评估、统计、快照校验和文件写入都会增加耗时及资源占用。对比速度时请保持开关一致。目录中的图像、样本、患者摘要和代码快照应按项目权限保管。

### 固定小样本过拟合

```powershell
python main.py --config configs/smoke/overfit.json --check
python main.py --config configs/smoke/overfit.json
```

也可复制任一完整实验，设 `experiment.mode` 为 `overfit`。原始配置和实际生效设置分别保存在 `config.json` 和 `config_resolved.json`。可先用 `--show` 核对。预检对选中的训练样本运行前向和反向，不更新参数，不创建运行目录。

1. 按清单顺序选择前 `cases` 个训练序列，每例最多取中央 `slices_per_case` 层。沿用数据集索引和分组核查，仅加载训练影像。固定倍率与截止，关闭预取、随机变换、交换倍率、随机截频和噪声。一次性在 CPU 完成整图退化、按任务归一化、升网格和可用的真值分解。指定窗口时取对齐采样网格的中央块，无窗口时保留整图。固定样本驻留 CPU。
2. 每一步按 `batch_size` 分批送入训练设备，遍历全部固定切片和所选任务，按切片数累积梯度，最后统一更新一次。沿用模型、损失、优化器、精度和梯度裁剪。示例只选 xy。每步更新后用 FP32 在同一小组上测量，调度器按步推进，Plateau 监控该组损失。总步数取 `overfit.steps`，覆盖 `training.epochs`。
3. 查看 `overfit/summary.json` 中的 `loss_reduction`（相对第 0 步）、`improved`（最终损失是否下降）、`beats_input`（最终 SR MAE 是否小于底图 MAE）和 `best_step`。先确认损失下降，再检查是否超过底图。两项只用于诊断学习能力，泛化性能仍需看正式验证。这里不访问验证影像，不启用验证探针、Train Eval、额外底图评估或随机增强统计，不写正式的验证报告和实验汇总表。
4. `overfit/metrics.csv` 在起点、每 `interval_steps` 步和末步记录。MAE、MSE 按切片及任务等权，PSNR 由汇总 MSE 计算，分量 RMS 仅统计 xy。打开 `debug.prediction_preview.enabled` 后，在 `overfit/predictions/index.html` 按步比较相同训练列。支持原有输入预览、健康监测和损失分解，`debug/health` 把本次运行段汇成一轮，`steps.csv` 记录更新前的训练量。
5. 权重与快照单独保存在 `overfit/`。按原 `checkpoint` 开关，`best.pt` 取更新后固定组损失最小的一步，`last.pt` 在输出步保存，`epoch_NNNN.pt` 按 `save_interval` 步留档。用 `checkpoint.resume_from` 指向完整快照并提高总步数即可继续。新目录从恢复步开始导出，摘要保留最初第 0 步的基准。正式训练与过拟合快照不可混用。

### 训练增强与读取性能

纯影像训练每例依次抽取 `augmentation.flip_x_probability`、`flip_y_probability` 和 `rotate90_probability`，分别对应沿图像列左右翻转、沿行上下翻转和逆时针转 90°。默认均为 0。整例切片、HR 和可选标签使用相同变换，90° 旋转同时交换高宽和 dx、dy。变换后再生成 LR，三个任务共享几何变换。`swap_axes` 仅交换倍率。非方形图像使用随机旋转前建议执行 `--check` 核对两种方向的网格。

几何增强按研究设计选择。对方向、左右侧或采集轴有明确要求时应谨慎使用。任意角旋转与缩放会引入插值，额外模糊会改变频带对照条件。带原始复数 K 空间的序列保持原方向，在 CPU 上先截频再做 RSS，仍可使用训练随机倍率、截频和 LR 噪声。验证与评测保持固定处理。

| 目标 | 建议 |
|---|---|
| 减少压缩影像重复解码 | 规整数据集可预建[干净切片缓存](../scripts/data/ORGANIZE.md#在线退化与缓存)，有效时自动命中。真实复数观测仍需读取 K 空间 |
| 隐藏下一例的读取等待 | 多例训练可设 `data.prefetch: true`。一个后台线程按既定顺序预读下一例，额外占用一例的主机内存。单例训练自动走同步路径 |
| 节省显存 | 默认 `preprocessing.degradation_device: "cpu"`，在 CPU 准备整例观测，按批传给模型设备，在模型设备升网格 |
| 加速图像域退化 | `runtime.device: "cuda:0"` 配合 `preprocessing.degradation_device: "model"`，纯影像 HR 每例传一次，几何增强、退化、加噪、归一化和模型输入都在 GPU。CPU 模型仍用 CPU |
| 减少 GPU 退化临时张量 | `preprocessing.chunk_slices` 默认 8，减小可降低 FFT 和加噪的临时显存。整例 HR、各任务 LR 仍需驻留，归一化仍按整例计算。训练批量由 `training.batch_size` 独立控制 |

双轴 ×2、三个任务、单通道 FP32 时，HR 和三份 LR 常驻显存约为 `4 × S × H × W × (1 + 1/2 + 1/2 + 1/4)` 字节。150 层 256 × 256 约为 84.4 MiB，需另计临时张量、模型和训练状态。预读与预览可在续训时切换。几何概率、退化设备与分块设置会进入续训一致性检查，切换 CPU / GPU 或分块方式可能改变噪声抽样顺序。

### 截止频率和加噪

**频率按倍率对应的截止边界指定比例。** 仅 F 支持。设某个降采样轴原长为 L，倍率为 r，`frequency_cutoff` 为 c，取值范围 (0, 1]。`"auto"` 对应 1，保持原算法。图像域模拟保留 `|k| < c × L / (2 × r)`，未降采样的轴不截频。

| 原长和倍率 | 配置 | 该轴保留的频率索引 | LR 轴长 |
|---|---|---|---|
| 256，×2 | `"auto"` | −63 到 +63 | 128 |
| 256，×2 | `0.75` | −47 到 +47 | 128 |
| 256，×4 | `"auto"` | −31 到 +31 | 64 |

- `random_cutoff: null` 始终使用固定值。设为 `[0.8, 1.0]` 时，训练每例在区间内均匀抽一次，覆盖固定值。该例的 x、y、xy 任务共用同一比例。升网格、网络投影和辅助监督都在各自网格按同一比例计算边界。验证与加载权重评测均使用固定值。
- 真实复数 K 空间默认沿用原来的中央矩形裁取。比例小于 1 时，先在裁出的复数矩阵上将通带外置零，再逐线圈逆变换并合成 RSS。矩阵尺寸与视野不变。B 只允许默认截频设置。M 仍走原压力测试入口。
- 高斯噪声标准差为干净 LR 切片最大绝对值乘以从 `[noise_min, noise_max]` 均匀抽取的系数。两端相同可固定强度。下限默认 0，上限省略或为 null 时，规整数据集取 0.01，旧 CSV 取 0。使用加噪后的整例 LR 计算该任务的归一化尺度。验证和评测关闭训练噪声。

### 优化器、学习率和精度

三个优化器共用 `lr`、`weight_decay`。Adam 和 AdamW 使用 `betas`、`eps`。SGD 使用 `momentum` 和 `nesterov`，开启 Nesterov 时动量须大于 0。完整配置列出了两组字段，未启用的参数保留默认值即可。AdamW 如需权重衰减，应显式设置非零值。

| 可直接替换的 `scheduler` 对象 | 生效方式 |
|---|---|
| `{"name": "none"}` | 固定学习率 |
| `{"name": "StepLR", "step_size": 5, "gamma": 0.5}` | 每完成 5 轮，下一轮学习率减半 |
| `{"name": "CosineAnnealingLR", "t_max": 10, "eta_min": 1e-6}` | 第 10 次调度后达到最低值。超过该周期继续运行时学习率会回升，续训保持原周期 |
| `{"name": "ReduceLROnPlateau", "factor": 0.5, "patience": 2, "min_lr": 1e-6}` | 监测验证患者平均前景 NRMSE，连续 3 轮没有足够改善后减半，最低 1e-6 |

- `mixed_precision: true` 在 CUDA 上选 FP16 并启用动态损失缩放，在 CPU 上选 BF16。也可显式指定 `"bf16"` 或 `"fp16"`，FP16 要求 CUDA。仅训练前向和损失启用自动混合精度，低精度张量做 FFT 前转换到 FP32。每批在所有任务梯度累积完毕后，按需反缩放、裁剪，再更新一次。验证沿用 FP32。
- `deterministic: true` 在本次运行内要求 PyTorch 采用确定性算法，遇到不支持的算子会报错。相同种子无法保证不同设备和软件版本间逐位一致。

## IP-001 整例推理

完整基线的 `inference` 开关全部关闭。旧 JSON 可以省略整组，旧检查点沿用原预测路径。查看示例的合并配置可用 `python main.py --config configs/IP-001/b14.json --show`。加 `--check` 代替 `--show` 会核对数据、冻结权重和第一例验证推理，不更新权重。两个选项都省略时会进入训练。

| 开关 | 开启后的作用 | 依赖 |
| --- | --- | --- |
| `s6` | 主干从整例峰值连续过渡到相邻层平滑峰值。按层调整预测与底图之间的高频差值 | 可单独开启 |
| `smooth` | 冻结校正器始终按整例 LR 峰值估计低频场 | `smooth_checkpoint` 和 `smooth_sha256` |
| `b6_5` | 层间平滑原场，按新旧风险图 3∶1 混合减量。新图保留一半原值，旧图全量平滑 | `smooth` |
| `directional_windows` | 根据原场的正向提亮量追加限幅。xy 用 0.020～0.030 中窗，x、y 用 0.020～0.035 宽窗，阈值以整例 LR 峰值为单位 | `smooth` |
| `d100` | 仅对 xy 中窗的追加扣减场再做两次层间平滑，恢复该场平滑前每层的均值。单轴仍用 B10-4 宽窗 | `directional_windows` |

按表从上到下依次启用，就能复查每一步的效果。最终组合打开五项，输出为调幅后的图像加上校正场，不截断灰度。权重使用 P1-B 第 2000 步的 smooth 文件，读取第 0 折。相对路径从项目根目录解析，文件本身不随代码分发。切换校正器时同步更换文件和摘要，示例中的频带 L1 指校正器的来源，训练主损失仍为原有 L1。

**使用范围**　已核验 M4Raw T1 真实复数 K 空间，完整且有序的 18 层，目标 256 × 256，F ×2、完整截止比例和硬投影。JSON 验证使用 xy。独立推理也支持 x、y，输入为按原顺序排列的 18 层实值 LR，不能把多个病例拼成一例。开启时不支持中央截层、图像模拟验证或过拟合模式。验证和 Train Eval 会检查真实 K 空间，独立 `.npy` 推理只能检查形状与采样参数。

**训练与记录**　训练前向、损失、优化器和训练样本预览均沿用原路径。验证指标、验证图、Train Eval 和最佳轮次使用最终输出，模型探针观察校正前的主干。验证指标会影响选模和依赖验证值的调度器。运行配置和检查点会记录启用的推理方案。续训需要相同的开关和权重摘要，允许文件搬迁。原有 `scripts.sr eval` 和 `infer` 会按检查点记录的路径加载校正器，换机器需保留该文件的可访问路径。

**已有冻结主干**　无需启动训练即可在 Python 中给已装载的 IP-001 指定策略。下例中的 `model`、`low`、`op` 和 `spacing` 分别是已有主干、单例 LR 张量、采样算子和目标像素间距。

```python
from pathlib import Path
from src.config import load_config
from src.evaluation import predict
from src.inference import build_policy

cfg = load_config(Path("configs/IP-001/b14.json")).settings
policy = build_policy(cfg.inference, next(model.parameters()).device)
output = predict(model, low, op, spacing, cfg.training.batch_size, policy=policy)
```

## 保存与重跑

正式训练的运行目录形如 `runs/IP-001/baseline/年月日_时分秒_微秒_seed28/`，同时启动的同名实验也分开保存。下表列出正式训练的记录，过拟合模式的文件见[固定小样本过拟合](#固定小样本过拟合)。

| 文件 | 内容 |
|---|---|
| `config.json`、可选的 `config_base.json` | 启动时的原始 JSON 和父配置副本 |
| `config_resolved.json` | 独立可运行的完整配置，含默认值与绝对路径 |
| `environment.json`、`splits.json` | 环境、Git 版本与源码摘要、数据清单摘要、训练和验证患者及序列数。摘要用于检查版本差异，不备份影像本身 |
| `training.log`、`training.json`、`metrics.csv` | 本次控制台记录、逐轮报告、成功结束后导出的逐轮损失和验证指标。每行 `lr` 是该轮更新实际使用的学习率 |
| `best.pt`、`validation.json` | 验证患者平均前景 NRMSE 最低的模型及对应报告。关闭 `save_best` 只停用权重导出，保留报告 |
| `last.pt` | `save_last: true` 时在每轮验证和调度完成后原子替换，用于恢复训练 |
| `epoch_0005.pt` 等 | `save_interval: 5` 时每 5 轮另存完整状态。默认 null 关闭定期留档 |
| `status.json` | 启动和结束时间、状态、最佳轮次或错误类型。强制结束进程时可能保留 running 状态 |

`output_root/experiments.csv` 每次运行结束后追加一行。首次遇到第一或第二阶段的标准表头时，保留旧行，新增列留空。先按 `status=completed` 筛选，核对数据划分、切片范围和验证退化，再比较 `val_fg_nrmse`、`val_psnr_db` 和 `val_ssim`。三项均来自同一个最佳验证轮次，测试集不参与选模。Windows 上请避免让其他软件独占该表。

### 从完整轮次继续

假设基准实验已完成 3 轮，计划训练到第 10 轮。在 `configs/IP-001/resume.json` 写入以下配置，将两处 `<运行目录名>` 换成同一个实际目录名。使用上次的完整配置作为父文件，也适用于原先用 `extends` 启动的实验。

```json
{
  "$schema": "../experiment.schema.json",
  "extends": "../../runs/IP-001/baseline/<运行目录名>/config_resolved.json",
  "experiment": { "name": "continued" },
  "model": { "init_checkpoint": null },
  "training": { "epochs": 10 },
  "checkpoint": { "resume_from": "runs/IP-001/baseline/<运行目录名>/last.pt" }
}
```

```powershell
python main.py --config configs/IP-001/resume.json --check
python main.py --config configs/IP-001/resume.json
```

- 新目录保留前 3 轮的历史和最佳结果，从第 4 轮开始。中途未完成的一轮会重新执行。总轮数须大于已完成轮数。上一个实验目录保持原样。
- `last.pt` 和定期快照都包含当前权重、最佳权重与报告、优化器、调度器、FP16 缩放状态、随机状态和训练历史。多个定期快照会增加磁盘占用。只需要推理权重时可将 `save_last` 设为 false、`save_interval` 设为 null。
- 续训核对网络、采样、训练与优化参数、设备、线程以及有序训练和验证数据。数据检查使用患者与序列信息、源文件路径、大小和修改时间的摘要，不逐字节比较影像。保持原数据、代码和运行环境不变。改动学习率或网络结构请另开实验。
- 重新从头训练可使用完整配置并将 `resume_from` 清空。仅 `adaptive` 支持以 `model.init_checkpoint` 从匹配的等权 IP-001 `best.pt` 初始化主干，与续训互斥。独立测试、推理、配对比较仍使用 [原命令行](../README.md) 和 `best.pt`。第一阶段的推理权重不含续训状态。

## 新增模型

复用 Restorer 的模型在 `src/models/__init__.py` 的 `MODELS` 注册后即可由配置选择，构造器需接收宽度、深度和主干关键字参数。需要其他参数时同步扩展 `src/config/settings.py` 中的模型参数类型与 `Model.spec()`，确保 `build_model` 和 `restore` 可由同一份参数重建网络。优化、精度和续训逻辑分别由 `src/optimization.py`、`src/checkpoints.py` 统一处理。配置定义或注册表变动后，从根目录运行 `python -m src.config.schema` 更新编辑器提示，再执行 `python -m pytest -q tests`。

需要专属探针时，在 `src/diagnostics/probes.py` 中用 `@register_probe("模型注册名")` 注册一个接收 `Sample` 的函数。输入包含 CPU 底图、HR、预测分量副本、采样算子及原始 K 空间标记。返回列名固定的标量字典，以 `None` 标记不可用项，避免覆盖公共列。未注册专属探针的模型自动保留底图和最终输出比较。更新配置 Schema 后也要运行 `node docs/flow/build-catalog.cjs` 同步离线页面。

深度指标用 `src/diagnostics/deep.py` 的 `@register_deep_probe("模型注册名")`，接收 `sample, block`，返回同样格式的标量字典。共享模块的调用次序已由通用观察器记录。需要显示分支名称时，按模型类在 `src/diagnostics/modules.py` 用 `@call_label.register` 扩展。梯度冲突沿用 `training.loss` 的可导目标，新增辅助损失时将对应标量一并暴露给 `objectives`。
