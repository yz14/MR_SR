# 训练诊断与续训关联

## 边界

- `src/config/settings.py::Debug` 定义独立开关。默认关闭，`configs/IP-001/standard.json` 通过单层继承启用常用组合。同步更新编辑器 Schema 及离线目录，见[索引](../INDEX.md)。
- `src/experiment.py::fit` 保持训练、正式验证、选模和调度顺序。停止使用某项诊断不应改变模型、优化器、随机状态或验证结果。跳过预检输出，额外推理只在训练轮末执行。
- `src/diagnostics/predictions.py::isolated_inference` 保存 Python、NumPy、CPU 及训练设备随机状态，以及各子模块的训练模式和缓冲区。新探针优先处理已有预测的脱离计算图副本。

## 同口径评估

- `cohort.py::select_patients` 只接受 train，按种子与患者摘要选择，保留入选患者的所有序列。原始序号与输入预览、增强记录一致。切片范围沿用 `data.central_slices`。
- `EvaluationMonitor.train_eval` 在独立推理上下文中调用正式 `evaluate`。训练几何与固定验证网格不兼容时，`CohortLog.skip` 写出原因。正式验证仍执行原检查。
- `src/evaluation.py::predict` 只在需要底图的首次评估中回传实际升网格输入。按当前序列分配 CPU 缓冲区，随后只缓存标量与标识，不按患者驻留影像。
- `CohortLog.record` 读取正式评分结果，独立补充 MAE 和同尺度输入分数。每次核对网格、参考图及观测摘要。`finish` 使用 `metrics.summarize` 在患者内等权平均序列，再等权平均患者。RSS 的线性指标及不可计算的比率留空。
- `debug/evaluation/` 只记录本段。输出字段、差值方向见[配置指南](../../../configs/README.md#同口径评估与患者记录)。

## 增强统计

- `src/training.py::train_epoch` 将整例观测送至 `augmentation.py::AugmentationMonitor.begin_case`，共用模型输入回调 `capture`。禁止重新采样或自行重做退化。
- `Intensities` 对实际图像按像素数合并均值和总体方差，仅对分位数使用受限采样。序列结束释放采样张量，轮末按任务及数据来源汇总。
- `src/data/volumes.py::Case.dataset_label` 区分清单中的数据集标签和规整数据的缓存字段。诊断用 `patient_key`，不得记录原始患者名或影像路径。

## 模块和梯度

- 四个开关及抽样频率见[深度诊断](../../../configs/README.md#模块与梯度深度诊断)。`configs/IP-001/deep.json` 直接继承完整基线，与 standard 并列。`diagnostics.training_observers` 供正式训练和过拟合共同调用。预检通过 `modules.selected_modules` 核对模块名。
- `modules.py::ModuleDiagnostics.begin_step` 分别生成当步的激活和更新观察器。`ActivationTrace.forward` 仅在实际训练前向内短暂安装 hook，按任务、模块、调用次序统计，不保留特征或反向图。新模型可通过 `call_label.register` 注册分支名。
- `optimization.py::UpdatePolicy.step` 先反缩放一次，再由 `ModuleUpdates.before_step` 取裁剪前梯度并复用健康监测的参数副本。优化器执行后、健康监测释放副本前计算参数差量，单独标记 AMP 跳步。父模块递归包含子模块。
- `fixed.py::fixed_batches` 供过拟合和冲突分析共用，先算整例尺度，再截取固定切片与窗口。`conflict.py::GradientConflicts.sample` 在隔离随机流内按模型注册名创建 CPU FP32 副本，仅副本调用 `training.loss(objectives=...)` 提取可求导损失。任务间比较只统计两侧都参与求导的参数。
- `probes.py::ProbeSuite` 统一接收原验证前向，普通及深度探针有独立采样频率、配额与 CPU 副本。`deep.py::register_deep_probe` 注册专属指标，复用 `pilot.error_budget`、`ceiling_db` 和 `oracle_corner`。RSS 不构造线性分量真值。过拟合模式关闭两个验证探针。

## 续训

- `src/management/runner.py` 在记录配置和环境后创建 `RunLineage`。`start` 在 `TrainingState.create` 完成校验和恢复后读取真实历史长度。源码包只包含项目 Python 文件。
- `advance` 在快照原子保存后更新摘要。过拟合从独立目录的完整快照恢复，以 step 为单位。warm start 只记录来源。
- `finish` 只从直接父运行读取既有汇总，截取至恢复边界并追加本地段，保留来源运行 ID。旧运行缺少可核对记录时写警告，不能把未验证历史作为本段指标。
- 详细表、图像与源码快照留在各自运行段。训练行为与诊断开关分离，避免将这些数据写入训练签名。

## 验证

- 核心测试为 `tests/test_cohort_diagnostics.py`、`tests/test_augmentation_stats.py`、`tests/test_lineage.py`。联合开关下的数值等价和过拟合隔离见 `tests/test_training_debug.py`、`tests/test_overfit.py`。
- 模块调用次序、异常清理、实际更新量、AMP 跳步见 `tests/test_module_diagnostics.py`。已知频带误差、块级择优、同一切片的梯度余弦及模型兼容性见 `tests/test_deep_probes.py`。
- 从仓库根目录执行 `python -m pytest -q tests`、`node --test tests/flow-pages.test.cjs`、`node docs/flow/build-catalog.cjs --check`。本机 Python 和影像读取环境见[项目说明](../../../README.md#在本机验证)。
