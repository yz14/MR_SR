# MR_SR 代码地图

本项目用 Python 与 PyTorch 做二维 MRI 面内超分的回顾性实验。先根据本页定向查找符号，代码有变动时同步更新索引。命令示例见[项目说明](../../README.md)，数据边界见[实验决策](decisions.md)。

## 路由

| 任务 | 入口与约束 |
| --- | --- |
| 下载、预览公开样本 | `scripts/download/run_download.py::main` 和 `scripts/download/inspect_samples.py::main`。详见同目录 README |
| 上传代码、下载训练结果 | [服务器同步](../../README.md#与-gpu-服务器同步)用根目录 `upload_code.py` 和 `download_results.py`。`scripts/server_transfer.py` 两端共用目录边界、文件筛选、摘要和暂存逻辑，经 OpenSSH 别名 `gpu` 连接。上传白名单与结果下载隔离，测试用本地子进程模拟服务器，见 `tests/test_server_transfer.py` |
| 服务器公开数据一键规整 | [操作说明](../../scripts/data/ORGANIZE.md#直接规整公开数据)。`scripts/data/prepare_{ixi,m4raw,oasis1}.py` 共用 `prepare_public.py::main`，`src/data/public.py::plan_dataset` 按原始目录建表并核对分组，`import_plan` 调用 `import_csv` 和 `read_datasets`。报告与本次 CSV 在 `runs/organize/public_<时间戳>/`。见 `tests/test_public_preparation.py` |
| 建表与旧版数据集 | `scripts/data/build_splits.py`、`scripts/data/audit_private_mr.py` 和 `src/data/splits.py::SplitRecord`。旧版幅度及复数截频在 `src/data/degradation.py` |
| 数据规整和更新清单 | [入库说明](../../scripts/data/ORGANIZE.md)及 `scripts/data/organize.py::main`。CSV 导入与手工追加分别看 `src/data/ingest.py::import_csv` 和 `index_folder`。DICOM 坐标、标签放回看 `src/data/conversion.py` |
| 同名配对和混合数据集 | `src/data/catalog.py::inventory`、`read_lists`、`assignments`、`publish`。实验用 `src/data/volumes.py::read_datasets`，旧 CSV 用 `read_manifest`，先检查患者分组 |
| 读取、缓存和退化 | `src/data/volumes.py::load_volume`、`Volume.observe`，可选二维缓存见 `src/data/cache.py`。原始复数数据只在 `src/data/kspace.py::truncate` 截频后合成 |
| 训练预读、几何变换与 GPU 退化 | `src/data/online.py::training_volumes` 预读下一例，`OnlinePolicy.prepare` 处理纯图像变换及设备，`observe` 分层退化、加噪并计算整例尺度。配置在 `ExperimentConfig.train_config`，方向预检在 `src/management/preflight.py::_check_grids` |
| 输入和 HR 人工核对 | [使用说明](../../configs/README.md#核对进入模型的图像)。`src/training.py::batch_loss` 在模型调用前送出实际图像对，`src/input_preview.py::InputPreview` 独立抽样并写入本地 HTML 和 JSON。核对预览、预读、随机状态和 CUDA 见 `tests/test_online_inputs.py` |
| 健康监测与损失分解 | [训练诊断](../../configs/README.md#训练诊断)由 `src/config/settings.py::Debug` 开关，`src/experiment.py::fit` 管理轮次。`src/training.py::loss` 传出原始分量，`src/optimization.py::UpdatePolicy.step` 在反缩放后、裁剪前和更新后调用 `src/diagnostics/health.py::HealthMonitor`，独立写入 CSV 和事件日志 |
| Train Eval、底图和逐患者对照 | [字段及统计口径](../../configs/README.md#同口径评估与患者记录)。`src/diagnostics/cohort.py::EvaluationMonitor` 固定抽取训练患者，`CohortLog` 复用 `src/evaluation.py::evaluate` 的逐序列输出。底图来自首次验证的实际输入，按 `src/metrics.py::summarize` 计算患者均值。见 `tests/test_cohort_diagnostics.py` |
| 真实增强分布 | `src/diagnostics/augmentation.py::AugmentationMonitor` 从 `train_epoch` 的实际观测和 `batch_loss` 的输入回调汇总，按任务记录强度、噪声与质量，共享裁块只写一次。见 `tests/test_augmentation_stats.py` |
| 续训溯源与跨运行历史 | `src/management/lineage.py::RunLineage` 由 `runner` 创建，在训练轮末或过拟合的留档步记录摘要，截断分支后联接可验证的父历史。配置、诊断和源码归档均独立于训练状态。见 `tests/test_lineage.py` 和[模块说明](modules/training-diagnostics.md) |
| 验证模型探针 | [指标说明](../../configs/README.md#模型探针)。`src/diagnostics/probes.py::ValidationProbes` 复用 `predict` 原始输出和 `predictions.py::ValidationReservoir`，在隔离随机环境中对 CPU 副本调用 `measure`。按注册名用 `register_probe` 扩展，见 `tests/test_model_probes.py` |
| 激活、模块参数更新、梯度冲突与深度探针 | [配置和记录](../../configs/README.md#模块与梯度深度诊断)及[模块说明](modules/training-diagnostics.md)。`diagnostics/modules.py::ModuleDiagnostics` 观测训练前向和优化器执行，`conflict.py::GradientConflicts` 在 CPU 副本上求导，`probes.py::ProbeSuite` 将验证输出交给 `deep.py::measure_deep`。测试见 `test_module_diagnostics.py` 和 `test_deep_probes.py` |
| 小样本过拟合 | [运行说明](../../configs/README.md#固定小样本过拟合)。`experiment.mode=overfit` 在 `management/preflight.py::resolve_cases` 只选训练序列，由 `runner.py` 分流到 `src/diagnostics/overfit.py::run_overfit`。固定样本按切片和任务加权，复用原损失和优化策略。快照按模式隔离，训练集损失不进入验证选模和实验表，见 `tests/test_overfit.py` |
| 轮末预测与固定样本 | `src/input_preview.py::PairSampler` 采集实际训练对，`src/evaluation.py::predict` 提供验证预测回调。`src/diagnostics/predictions.py::PredictionMonitor` 以独立随机流选样、恢复本地固定样本、隔离额外前向。`gallery.py` 导出离线页面和拼图。诊断设置与影像不进入快照签名，训练、续训及 AMP 一致性测试见 `tests/test_training_debug.py` |
| 调整投影、倍率、截频或采样起点 | `src/operators.py::Sampling`，参数顺序为 x、y，张量末两维为 y、x。图像与自定义复数频带共用 `frequency_limit`。评测从权重继承固定截止比例 |
| JSON 实验入口与参数 | [实验指南](../../configs/README.md)、`main.py::main`。单层继承和路径见 `src/config/loader.py::load_config`，参数定义与训练映射见 `src/config/settings.py::ExperimentConfig`、`Model.spec`。字段变化后用 `python -m src.config.schema` 更新编辑器提示 |
| 预检、快照与实验表 | `src/management/runner.py::execute` 调用 `preflight.py::check_training` 或原有 `fit`。两者共享 `src/experiment.py::prepare_training`。`src/management/records.py` 管理运行目录、数据清单摘要、最佳验证轮次和 CSV。新旧入口对照见 `tests/test_managed_runs.py` |
| 优化器、调度器和训练精度 | `src/config/settings.py::ExperimentConfig.optimization` 生成策略，`src/optimization.py::Optimization.build` 创建优化器、调度器和 `UpdatePolicy`。后者管理混合精度、梯度反缩放与裁剪。确定性算法的开关由 `runner.execute` 限定到单次运行 |
| 续训、定期留档与最佳权重 | `src/checkpoints.py::TrainingState.create` 在预检和训练时核对并恢复完整状态。`finish_epoch` 在正式验证后调用 `advance` 调度并保存，独立过拟合按步调用 `advance`。`src/experiment.py::restore` 读取推理权重。连续训练和续训对照见 `tests/test_training_options.py` |
| 新方案与对照 | `src/models/__init__.py::MODELS`、`src/models/common.py::Prediction`。IP-001 在 `src/models/ip001.py::Relay`，其余对照在 `src/models/controls.py` |
| 交互训练流程图 | [流程.html](../流程.html) 可离线打开。向 `docs/flow/plans.js` 登记方案，按需覆盖 `pipeline.js` 的步骤。`InPlaneFlow.describe` 计算退化顺序、网格、设备流转和损失，`page.js` 和 `style.css` 负责呈现 |
| 离线配置与网格 | 见 [使用与维护](../flow/README.md)。`docs/flow/config.js` 校验合并配置，`experiment.js` 映射参数与示例抽样，`grid.js` 检查训练和固定验证网格，`panel.js` 提供手动对齐。修改内置实验或 Schema 后用 `node docs/flow/build-catalog.cjs` 更新离线快照，回归测试见 `tests/flow-pages.test.cjs` |
| 实验摘要与人工核对 | `docs/flow/controls.js` 管理两页状态和链接，`summary.js` 提供实验摘要、设备表与同标签页参数交接，`records.js` 匹配预览图像与标注，`consistency.js::FlowAudit` 提取训练记录可比字段，核对配置与单列、同批及同例样本，`preview.js` 展示差异及逐列回放。图像仅在本页读取 |
| 模型架构图 | [IP-001](../models/IP-001/index.html) 的 `relay.js::RelayView.describe` 生成调用路径、共享参数量、投影网格、分量损失和独立推理信息，`model.js` 关联总图、五通道输入和转置顺序。在 `plans.js` 填写相对流程页的 `architecture` 路径接入第 7 步，同一路径的方案共用切换菜单 |
| 复用架构图组件 | 在 `docs/models/` 下为新方案建页。`shared/page.js::ModelPage.mount` 绑定控件、双向链接与点击展开。`shared/diagrams.js::ModelDrawing` 提供网络图标、特征图、采样掩膜与连线。`operation`、`operationChain`、`residualBlock` 共用算子描述，参数示例见 `IP-001/relay.js` 的 `backbone` 和 `gateLayers`，配套样式在 `shared/style.css` |
| 改训练或验证选模 | `src/training.py::train_epoch`、`batch_loss`、`src/experiment.py::fit`，按开发患者前景 NRMSE 选择权重 |
| 推理、评测与配对 | `src/evaluation.py::predict`、`evaluate`，`src/metrics.py::score`、`summarize` 和 `paired_nrmse` |
| IP-001 整例推理 | [开关与边界](../../configs/README.md#ip-001-整例推理)。`src/inference/options.py::Inference` 声明开关，`build_policy` 仅在启用时创建 `ip001.py::IP001Policy`。S6 只改变推理时的主干输入尺度和高频幅度，`smooth.py::FrozenSmooth` 单独读取冻结权重，`fields.py` 实现 B6-5、分方向限幅和 D100。验证和 Train Eval 传同一策略，`scripts/sr.py` 的 eval 和 infer 从检查点 details 恢复。开关及校正器摘要参与续训校验。见 `tests/test_ip001_inference.py` |
| 开发集诊断与结构探针 | `src/evaluation.py::pilot` 限制分组，`src/pilot.py::error_budget` 和 `oracle_corner` 测上限与互补。人工信号在 `src/probes.py::probe` |

## 数据流与扩展

1. 正式训练时，`main.py` 的 JSON 入口与 `scripts/sr.py::main` 的原命令行入口均组装清单、采样条件、模型和实验参数，调用同一训练循环。训练与评测各自读取完整序列，体数据约定为 `[S,1,H,W]`，单次网络输入为 `[N,1,H,W]`。
2. 纯影像可先做整例几何变换，`training_operator` 逐例选取训练倍率与截止比例，`online.observe` 分派至原始复数截频或 `Sampling.degrade`。按任务逐切片加噪，评测使用固定退化。用 `volumes.intensity` 统一强度单位，再由 `Sampling.lift` 升网格。模型只收到底图和条件，禁止传入真值条带。
3. 新方法在 `src/models/` 实现 `forward(base, op, spacing, *, hard)`，返回至少含 `image` 的 `Prediction`，在 `MODELS` 注册构造器。主干接收宽度、深度及可选卷积核与残差缩放参数。仅有最终图时自动使用重建损失。补充模型特有的约束测试。
4. `python -m pytest -q tests` 覆盖投影恒等式、网络接力、真实清单格式的合成小实验及配对统计。具体环境见根目录 README。

## 敏感区域与结构

`data/`、`datasets/` 可能含患者影像、缓存和清单，`runs/` 可能含逐例结果。三者均不入库。按受试者隔离数据，先导诊断仅限开发集。算法输出供研究验证。保持 `.gitignore` 中的 `/data/` 从根目录匹配，否则会漏掉两个同名源码目录。
