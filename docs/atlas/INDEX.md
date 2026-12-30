# MR_SR 代码地图

本项目用 Python 与 PyTorch 做二维 MRI 面内超分的回顾性实验。先根据本页定向查找符号，代码有变动时同步更新索引。命令示例见[项目说明](../../README.md)，数据边界见[实验决策](decisions.md)。

## 路由

| 任务 | 入口与约束 |
| --- | --- |
| 下载、预览公开样本 | `scripts/download/run_download.py::main` 和 `scripts/download/inspect_samples.py::main`。详见同目录 README |
| 建表与旧版数据集 | `scripts/data/build_splits.py`、`scripts/data/audit_private_mr.py` 和 `src/data/splits.py::SplitRecord`。旧版幅度及复数截频在 `src/data/degradation.py` |
| 新增实验数据格式 | `src/data/volumes.py::read_manifest`、`load_volume`、`audit`，全表先查泄漏，按序列读取 |
| 调整投影、倍率或采样起点 | `src/operators.py::Sampling`，参数顺序为 x、y，张量末两维为 y、x |
| 新方案与对照 | `src/models/__init__.py::MODELS`、`src/models/common.py::Prediction`。IP-001 在 `src/models/ip001.py::Relay`，其余对照在 `src/models/controls.py` |
| 改训练或验证选模 | `src/training.py::train_epoch`、`batch_loss`、`src/experiment.py::fit`，按开发患者前景 NRMSE 选择权重 |
| 推理、评测与配对 | `src/evaluation.py::predict`、`evaluate`，`src/metrics.py::score`、`summarize` 和 `paired_nrmse` |
| 开发集诊断与结构探针 | `src/evaluation.py::pilot` 限制分组，`src/pilot.py::error_budget` 和 `oracle_corner` 测上限与互补。人工信号在 `src/probes.py::probe` |

## 数据流与扩展

1. `scripts/sr.py::main` 组装清单、采样条件、模型和实验参数。训练与评测各自读取完整序列，体数据约定为 `[S,1,H,W]`，单次网络输入为 `[N,1,H,W]`。
2. `Sampling.degrade` 生成 LR。用 `volumes.intensity` 统一强度单位，再由 `Sampling.lift` 升网格。模型只收到底图和条件，禁止传入真值条带。
3. 新方法在 `src/models/` 实现 `forward(base, op, spacing, *, hard)`，返回至少含 `image` 的 `Prediction`，在 `MODELS` 注册宽度和深度构造器。仅有最终图时自动使用重建损失。补充模型特有的约束测试。
4. `python -m pytest -q tests` 覆盖投影恒等式、网络接力、真实清单格式的合成小实验及配对统计。具体环境见根目录 README。

## 敏感区域与结构

`data/` 可能含患者影像和清单，`runs/` 可能含逐例结果。两者均不入库。按受试者隔离数据，先导诊断仅限开发集。算法输出供研究验证。保持 `.gitignore` 中的 `/data/` 从根目录匹配，否则会漏掉两个同名源码目录。
