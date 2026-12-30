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
| `--check` | 检查设备、数据源、分组、模型和初始化权重，读取每个训练及验证序列的中央一层，检查整图与训练窗口对所有候选倍率的兼容性。用小型合成张量执行前向和反向。无参数更新，不创建运行目录 |
| 仅指定 `--config` | 训练并逐轮验证，自动保存快照和汇总。省去额外的逐例预检，实际训练仍执行原有校验 |

预检不估计完整训练的显存占用，也无法发现只出现在其他切片上的数据问题。小模型测试只验证程序能跑通。正式实验请根据数据量、硬件和比较方案设定训练预算。

## 选择实验

| 配置 | 用途 |
|---|---|
| [IP-001/baseline.json](IP-001/baseline.json) | 完整示例。IXI T1，F 双轴 ×2，原始面内尺寸，64 × 64 训练窗口，默认宽度 32、深度 4，CPU 运行 1 个 epoch |
| [IP-001/no_auxiliary.json](IP-001/no_auxiliary.json) | 沿用基准设置，关闭分量辅助损失 |
| [IP-001/no_noise.json](IP-001/no_noise.json) | 沿用基准设置，关闭 LR 训练噪声 |
| [IP-001/scale4.json](IP-001/scale4.json) | 固定双轴 ×4 |
| [baselines/direct.json](baselines/direct.json) | 跨目录继承 IP-001 的数据和训练预算，换用 Direct 模型，仅监督最终图像 |
| [smoke/ip001.json](smoke/ip001.json) | 每例仅取中央 1 层，训练块 16 × 16，宽度 4、深度 1 |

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
- 数据目录、清单、初始化权重、输出目录的相对路径均基于仓库根目录。也可写绝对路径。Windows 的 JSON 路径可用正斜杠，如 `D:/datasets`。编辑器读取本地 [JSON Schema](experiment.schema.json)，程序自行严格校验，无需联网。
- 可调参数以 [完整示例](IP-001/baseline.json) 为准。重复键、未知键、无效模型、错误类型、非有限数或不兼容的设置都会报错。建议改过数据集、随机倍率、网络或初始化权重后执行一次 `--check`。

## 参数速查

| 分组 | 调整方法 |
|---|---|
| `experiment` | `group` 和 `name` 是目录名，必填。`seed` 默认 28，沿用训练代码的 PyTorch 种子和独立采样生成器。`description` 记录目的，`output_root` 默认 `runs` |
| `runtime` | `device` 可设 `cpu` 或 `cuda:0` 等，`threads` 控制 PyTorch CPU 线程数 |
| `data` | 在 `datasets_root` 下按 `datasets` 的顺序合并已规整的数据集，如 `["IXI", "M4Raw"]`。混合模态时注意将 `modality` 设为 `null` 或所需序列。旧版 CSV 入口设置 `datasets: []`、`manifest` 和 `root`。`central_slices: null` 使用全部切片 |
| `preprocessing` | `patch_size: null` 训练整图，否则先整图退化和升网格，再同窗裁块。块边长需与每个训练倍率对齐。验证始终使用原生整图 |
| `degradation` | `family` 选 F 或 B，`scale` 顺序为 [横向, 纵向]。验证固定使用该倍率。训练可用 `random_scales: [2, 4]` 每例随机选一个等向倍率，或用 `swap_axes: true` 随机交换非等向倍率。两项互斥 |
| `augmentation` | `noise_max` 是每张干净 LR 峰值的比例上限，逐切片随机采样噪声标准差。0 关闭。省略或填 null 时规整数据集默认为 0.01，旧 CSV 默认为 0。验证关闭噪声 |
| `model` | `name` 来自 [模型注册表](../src/models/__init__.py)。`params.width` 为特征通道数，`params.depth` 为残差块数。仅 `adaptive` 可用 `init_checkpoint` 从匹配的等权 IP-001 权重初始化主干 |
| `training` | `epochs` 为总轮数，`batch_size` 为同一序列每批切片数。`tasks` 选 `["x", "y", "xy"]` 等权训练或 `["xy"]` 只训练双轴 |
| `optimizer` 和 `loss` | `lr` 为 Adam 学习率，`auxiliary` 为可用分量 L1 均值的权重，0 关闭。主损失沿用重建 L1 |

有真实复数 K 空间的序列使用 F 配置，读取器自动截取中央复数频谱并合成 RSS，这些序列只使用重建损失。M 属于压力测试，仍使用原评测入口。当前 F 截止频率由网格和倍率确定。流程沿用原生图像尺寸、现有缓存策略、固定优化器及逐轮验证。独立截止频率、图像重采样、加噪概率、学习率调度和断点续训未接入。

## 保存与重跑

运行目录形如 `runs/IP-001/baseline/年月日_时分秒_微秒_seed28/`，同时启动的同名实验也分开保存。

| 文件 | 内容 |
|---|---|
| `config.json`、可选的 `config_base.json` | 启动时的原始 JSON 和父配置副本 |
| `config_resolved.json` | 独立可运行的完整配置，含默认值与绝对路径 |
| `environment.json`、`splits.json` | 环境、Git 版本与源码摘要、数据清单摘要、训练和验证患者及序列数。摘要用于检查版本差异，不备份影像本身 |
| `training.log`、`training.json`、`metrics.csv` | 控制台训练记录、原生逐轮报告、成功结束后导出的逐轮损失和验证指标 |
| `best.pt`、`validation.json` | 验证患者平均前景 NRMSE 最低的模型及对应报告 |
| `status.json` | 启动和结束时间、状态、最佳轮次或错误类型。强制结束进程时可能保留 running 状态 |

`output_root/experiments.csv` 每次运行结束后追加一行。先按 `status=completed` 筛选，核对数据划分、切片范围和验证退化，再比较 `val_fg_nrmse`、`val_psnr_db` 和 `val_ssim`。三项均来自同一个最佳验证轮次，测试集不参与选模。Windows 上请避免让其他软件独占该表。

要用同一配置重新训练，可将上次运行的 `config_resolved.json` 传给 `--config`。这会新建运行目录并从头启动，仍需要原数据和指定的初始化权重。迁移机器后请核对绝对路径。独立测试、推理、配对比较仍使用 [原命令行](../README.md) 和 `best.pt`。

## 新增模型

复用宽度与深度的模型在 `src/models/__init__.py` 的 `MODELS` 注册后即可由配置选择。需要其他参数时同步扩展 `src/config/settings.py` 中的模型参数类型与 `Model.spec()`，确保 `build_model` 和 `restore` 可由同一份参数重建网络。配置定义或注册表变动后，从根目录运行 `python -m src.config.schema` 更新编辑器提示，再执行 `python -m pytest -q tests`。
