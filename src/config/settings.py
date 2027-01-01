"""Typed, strict configuration for the train/validation workflow."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    StringConstraints,
    model_validator,
)

from ..checkpoints import CheckpointPolicy
from ..data.online import OnlinePolicy
from ..inference.options import Inference
from ..models import MODELS
from ..operators import Sampling
from ..optimization import Optimization
from ..training import TrainConfig

PROJECT = Path(__file__).resolve().parents[2]
Text = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
Folder = Annotated[str, StringConstraints(pattern=r"^[\w][\w.-]{0,63}$")]
Factor = Annotated[int, Field(ge=2)]
Cutoff = Annotated[float, Field(gt=0, le=1)]


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Experiment(Section):
    group: Folder = Field(description="方案目录名，例如 IP-001")
    name: Folder = Field(description="组内实验名，例如 baseline")
    mode: Literal["train", "overfit"] = Field(
        "train", description="正式训练或独立的固定小样本过拟合测试"
    )
    description: str = ""
    seed: int = Field(28, ge=0, le=2**64 - 1)
    output_root: Text = Field(
        "runs", description="实验目录和 experiments.csv 的共同根目录"
    )

    @model_validator(mode="after")
    def safe_folders(self):
        reserved = {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            *(f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)),
        }
        for part in (self.group, self.name):
            if part.endswith(".") or part.split(".")[0].upper() in reserved:
                raise ValueError(f"Invalid experiment directory {part!r}")
        return self


class Runtime(Section):
    device: Text = Field("cpu", description="PyTorch 设备，例如 cpu 或 cuda:0")
    threads: PositiveInt = Field(1, description="PyTorch CPU 线程数")
    mixed_precision: bool | Literal["fp16", "bf16"] = Field(
        False,
        description="false 使用 FP32，true 在 CUDA 使用 FP16、CPU 使用 BF16，也可显式指定",
    )
    deterministic: bool = Field(
        False, description="要求 PyTorch 使用确定性算法，不支持的算子会报错"
    )

    def precision(self) -> str:
        if self.mixed_precision is True:
            return "fp16" if self.device.startswith("cuda") else "bf16"
        return self.mixed_precision or "fp32"


class Data(Section):
    datasets_root: Text = "datasets"
    datasets: list[Text] = Field(
        default_factory=list, description="规整数据集的目录名，与 manifest 二选一"
    )
    manifest: Text | None = Field(None, description="旧版 CSV 清单路径")
    root: Text = Field("data/raw", description="旧版 CSV 中的文件相对目录")
    modality: Text | None = Field(None, description="留空值 null 表示不过滤序列")
    central_slices: PositiveInt | None = Field(
        None, description="仅取每例中央若干层，null 使用全部层"
    )
    prefetch: bool = Field(
        False, description="训练时在 CPU 后台预读下一例，至多额外保留一例"
    )

    @model_validator(mode="after")
    def one_source(self):
        if bool(self.datasets) == bool(self.manifest):
            raise ValueError("Specify exactly one of data.datasets and data.manifest")
        if len({name.casefold() for name in self.datasets}) != len(self.datasets):
            raise ValueError("Duplicate data.datasets")
        return self


class Preprocessing(Section):
    patch_size: PositiveInt | None = Field(
        None, description="整图退化并升网格后对齐裁块，null 使用整图"
    )
    degradation_device: Literal["cpu", "model"] = Field(
        "cpu",
        description="model 可在训练所用 CUDA 上进行图像退化和加噪，原始 K 空间保留 CPU 路径",
    )
    chunk_slices: PositiveInt = Field(
        8, description="GPU 退化每次处理层数，整例 HR 和各任务 LR 仍驻留显存"
    )


class Degradation(Section):
    family: Literal["F", "B"] = Field(
        "F", description="F 频域截断或 B 分块平均，真实复数数据用 F"
    )
    scale: list[Factor] = Field(
        default=[2, 2],
        min_length=2,
        max_length=2,
        description="固定倍率 [横, 纵]，验证始终使用此值",
    )
    random_scales: list[Factor] = Field(
        default_factory=list, description="训练时每例随机选一个等向倍率"
    )
    swap_axes: bool = Field(
        False, description="训练时以 50% 概率交换横纵倍率，与 random_scales 互斥"
    )
    frequency_cutoff: Literal["auto"] | Cutoff = Field(
        "auto", description="F 截止边界相对原倍率边界的比例，auto 沿用原算法"
    )
    random_cutoff: list[Cutoff] | None = Field(
        None,
        min_length=2,
        max_length=2,
        description="仅训练时每例均匀抽取截止比例 [下限, 上限]",
    )

    @model_validator(mode="after")
    def exclusive(self):
        if self.random_scales and self.swap_axes:
            raise ValueError("random_scales and swap_axes are mutually exclusive")
        if self.family != "F" and (
            self.frequency_cutoff != "auto" or self.random_cutoff
        ):
            raise ValueError("frequency_cutoff and random_cutoff require family F")
        if self.random_cutoff and self.random_cutoff[0] > self.random_cutoff[1]:
            raise ValueError("random_cutoff must be ordered")
        return self

    def sampling(self) -> Sampling:
        cutoff = 1.0 if self.frequency_cutoff == "auto" else self.frequency_cutoff
        return Sampling(self.family, *self.scale, cutoff=cutoff)

    def train_operators(self) -> list[Sampling]:
        op = self.sampling()
        scales = [(s, s) for s in self.random_scales] or [(op.sx, op.sy)]
        if self.swap_axes:
            scales.append((op.sy, op.sx))
        return [
            Sampling(self.family, x, y, cutoff=c)
            for x, y in dict.fromkeys(scales)
            for c in dict.fromkeys(self.random_cutoff or [op.cutoff])
        ]


class Augmentation(Section):
    flip_x_probability: float = Field(
        0.0, ge=0, le=1, description="纯图像训练序列退化前左右翻转概率"
    )
    flip_y_probability: float = Field(
        0.0, ge=0, le=1, description="纯图像训练序列退化前上下翻转概率"
    )
    rotate90_probability: float = Field(
        0.0,
        ge=0,
        le=1,
        description="纯图像训练序列退化前逆时针转 90° 的概率，同步交换间距",
    )
    noise_probability: float = Field(
        1.0, ge=0, le=1, description="每个任务每张 LR 切片独立加噪的概率"
    )
    noise_min: float = Field(0.0, ge=0, description="相对切片峰值的噪声标准差下限")
    noise_max: float | None = Field(
        None,
        ge=0,
        description="相对每张 LR 峰值的高斯噪声标准差上限。0 关闭，null 沿用数据源默认值",
    )


class Health(Section):
    enabled: bool = Field(False, description="监测训练梯度、参数、输出和更新")
    interval_steps: PositiveInt = Field(20, description="每轮首批及每 N 批记录详细统计")
    module_gradients: bool = Field(True, description="按参数所属模块记录梯度")
    parameter_updates: bool = Field(True, description="抽查参数相对更新量")
    update_interval_steps: PositiveInt = Field(
        100, description="每轮首批及每 N 批抽查更新"
    )
    loss_breakdown: bool = Field(True, description="逐任务记录重建与辅助损失")


class PredictionPreview(Section):
    enabled: bool = Field(False, description="使用轮末权重输出训练和验证预测对照")
    interval_epochs: PositiveInt = Field(1, description="首轮、每 N 轮和末轮生成预览")
    train_samples: int = Field(6, ge=0, le=64, description="训练样本数，0 关闭此组")
    val_samples: int = Field(6, ge=0, le=64, description="验证样本数，0 关闭此组")
    fixed_samples: bool = Field(True, description="跨轮复用同一组样本和实际增强结果")
    show_error_maps: bool = Field(True, description="同时绘制输入和预测的绝对误差")
    error_multiplier: float = Field(4.0, gt=0, description="两行误差图的共同放大倍数")
    save_png: bool = Field(True, description="保存每轮拼图")
    save_html: bool = Field(True, description="保存离线浏览页及逐列参数")

    @model_validator(mode="after")
    def check_outputs(self):
        if self.enabled and not (self.train_samples or self.val_samples):
            raise ValueError("prediction_preview needs train_samples or val_samples")
        if self.enabled and not (self.save_png or self.save_html):
            raise ValueError("prediction_preview needs save_png or save_html")
        return self


class ModelProbes(Section):
    enabled: bool = Field(
        False, description="从正常验证前向中抽取固定整图，诊断模型分量与相对底图增益"
    )
    interval_epochs: PositiveInt = Field(
        5, description="第 1 轮、每 N 轮及最后一轮采集"
    )
    samples: int = Field(
        6, ge=1, le=64, description="最多保留的验证切片数，切片顺序与种子固定"
    )


class ModuleSampling(Section):
    enabled: bool = Field(False, description="在真实训练步上采集模块统计")
    interval_steps: PositiveInt = Field(100, description="每轮首步和每 N 步采集")
    modules: list[Text] = Field(
        default_factory=lambda: ["*"],
        min_length=1,
        description="匹配 named_modules 的完整路径，支持 * 和 ? 通配符",
    )


class Activations(ModuleSampling):
    samples: int = Field(1, ge=1, le=64, description="每次前向统计前 N 层切片的特征")


class GradientConflict(Section):
    enabled: bool = Field(
        False, description="固定训练样本，在独立 CPU FP32 副本上比较梯度"
    )
    interval_epochs: PositiveInt = Field(5, description="正式训练首轮、每 N 轮和末轮")
    interval_steps: PositiveInt = Field(25, description="过拟合首步、每 N 步和末步")
    samples: int = Field(1, ge=1, le=64, description="首例训练序列最多取中央 N 层")
    include_components: bool = Field(True, description="另比较各分量监督之间的梯度方向")


class DeepProbes(ModelProbes):
    oracle_block: int = Field(
        8, ge=1, le=1024, description="验证时用真值择优两条角带路径的方块边长（像素）"
    )


class TrainEval(Section):
    enabled: bool = Field(
        False, description="轮末按正式验证条件评估固定训练患者，仅用于诊断"
    )
    patients: PositiveInt | None = Field(
        4, description="按种子固定选取至多 N 位训练患者，null 表示全部"
    )
    interval_epochs: PositiveInt = Field(1, description="第 1 轮、每 N 轮和末轮测量")


class EvaluationLog(Section):
    baseline: bool = Field(
        False, description="对全部验证及入选 Train Eval 序列缓存升网格输入的同口径基准"
    )
    per_patient: bool = Field(False, description="保留每次评估的逐患者与逐序列指标")


class AugmentationStats(Section):
    save_windows: bool = Field(
        True, description="另存每层实际窗口、前景比例及各任务噪声参数"
    )
    enabled: bool = Field(False, description="按实际训练序列、任务和裁块记录增强分布")
    low_foreground_fraction: float = Field(
        0.01, ge=0, le=1, description="低前景窗口的前景像素比例上限"
    )


class Lineage(Section):
    enabled: bool = Field(
        False, description="记录续训链、来源权重摘要、配置差异和分段诊断历史"
    )
    snapshot_source: bool = Field(
        False, description="同时归档 main.py 和 src 下的 Python 源码"
    )


class Overfit(Section):
    cases: PositiveInt = Field(1, description="按训练清单顺序取前 N 例")
    slices_per_case: PositiveInt = Field(3, description="每例最多取中央 N 层")
    steps: PositiveInt = Field(
        250, description="过拟合总步数，每步对全部固定样本累积一次更新"
    )
    interval_steps: PositiveInt = Field(
        25, description="初始、每 N 步及末步输出固定样本上的指标与可选预览"
    )


class Debug(Section):
    input_pairs: int = Field(
        0,
        ge=0,
        le=64,
        description="首个实际训练轮次随机抽取的模型输入与 HR 对数，0 关闭",
    )
    health: Health = Field(default_factory=Health)
    prediction_preview: PredictionPreview = Field(default_factory=PredictionPreview)
    model_probes: ModelProbes = Field(default_factory=ModelProbes)
    activations: Activations = Field(default_factory=Activations)
    module_updates: ModuleSampling = Field(default_factory=ModuleSampling)
    gradient_conflict: GradientConflict = Field(default_factory=GradientConflict)
    deep_probes: DeepProbes = Field(default_factory=DeepProbes)
    train_eval: TrainEval = Field(default_factory=TrainEval)
    evaluation: EvaluationLog = Field(default_factory=EvaluationLog)
    augmentation_stats: AugmentationStats = Field(default_factory=AugmentationStats)
    lineage: Lineage = Field(default_factory=Lineage)


class Backbone(Section):
    width: PositiveInt = Field(32, description="主干特征通道数")
    depth: PositiveInt = Field(4, description="主干残差块数")
    kernel_size: PositiveInt = Field(
        3, description="Restorer 的奇数卷积核边长，自动对称填充"
    )
    residual_scale: float = Field(0.1, ge=0, description="每个残差块内分支的缩放系数")

    @model_validator(mode="after")
    def check_kernel(self):
        if self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        return self


class Model(Section):
    name: Text = Field("ip001", json_schema_extra={"enum": sorted(MODELS)})
    params: Backbone = Field(default_factory=Backbone)
    init_checkpoint: Text | None = Field(
        None, description="用等权 IP-001 的 best.pt 初始化 adaptive 主干"
    )

    @model_validator(mode="after")
    def registered(self):
        if self.name not in MODELS:
            raise ValueError(
                f"Unknown model {self.name!r}. Available models: {', '.join(MODELS)}"
            )
        if self.init_checkpoint and self.name != "adaptive":
            raise ValueError("init_checkpoint requires adaptive")
        return self

    def spec(self) -> dict:
        # Default backbone checkpoints keep exactly the original keys.
        return {
            "name": self.name,
            "width": self.params.width,
            "depth": self.params.depth,
            **self.params.model_dump(exclude_defaults=True),
        }


class Training(Section):
    epochs: PositiveInt = 1
    batch_size: PositiveInt = Field(1, description="每批切片数")
    gradient_clip: float | None = Field(
        None, gt=0, description="累积并反缩放后的全局梯度范数上限"
    )
    tasks: list[str] = Field(
        default=["x", "y", "xy"],
        description="三任务等权累积梯度，或仅训练 xy",
        json_schema_extra={"enum": [["x", "y", "xy"], ["xy"]]},
    )

    @model_validator(mode="after")
    def task_order(self):
        if self.tasks not in (["x", "y", "xy"], ["xy"]):
            raise ValueError("training.tasks must be ['x', 'y', 'xy'] or ['xy']")
        return self


class Optimizer(Section):
    name: Literal["Adam", "AdamW", "SGD"] = "Adam"
    lr: float = Field(1e-4, gt=0, description="初始学习率")
    weight_decay: float = Field(0.0, ge=0)
    betas: list[Annotated[float, Field(ge=0, lt=1)]] = Field(
        default=[0.9, 0.999],
        min_length=2,
        max_length=2,
        description="Adam 和 AdamW 的一、二阶矩衰减系数",
    )
    eps: float = Field(1e-8, gt=0)
    momentum: float = Field(0.0, ge=0, description="SGD 动量")
    nesterov: bool = False

    @model_validator(mode="after")
    def compatible(self):
        if self.name == "SGD":
            if self.betas != [0.9, 0.999] or self.eps != 1e-8:
                raise ValueError("SGD does not accept custom betas or eps")
            if self.nesterov and not self.momentum:
                raise ValueError("Nesterov requires positive momentum")
        elif self.momentum or self.nesterov:
            raise ValueError("momentum and nesterov apply only to SGD")
        return self

    def spec(self):
        params = {"name": self.name, "weight_decay": self.weight_decay}
        if self.name == "SGD":
            return dict(params, momentum=self.momentum, nesterov=self.nesterov)
        return dict(params, betas=tuple(self.betas), eps=self.eps)


class Constant(Section):
    name: Literal["none"] = "none"


class Step(Section):
    name: Literal["StepLR"]
    step_size: PositiveInt = Field(description="每隔多少轮衰减一次")
    gamma: float = Field(0.1, gt=0, le=1)


class Cosine(Section):
    name: Literal["CosineAnnealingLR"]
    t_max: PositiveInt = Field(
        description="余弦退火到最低学习率所用轮数，续训时保持不变"
    )
    eta_min: float = Field(0.0, ge=0)


class Plateau(Section):
    name: Literal["ReduceLROnPlateau"]
    factor: float = Field(0.1, gt=0, lt=1)
    patience: int = Field(10, ge=0, description="允许验证集前景 NRMSE 未改善的轮数")
    min_lr: float = Field(0.0, ge=0)


class Checkpoint(Section):
    save_best: bool = Field(True, description="导出最佳验证轮次 best.pt")
    save_last: bool = Field(True, description="每轮保存可续训的 last.pt")
    save_interval: PositiveInt | None = Field(
        None, description="每隔 N 轮额外保留完整训练状态"
    )
    resume_from: Text | None = Field(
        None, description="从完整轮次快照恢复，新实验保留历史和最佳权重"
    )

    def policy(self):
        return CheckpointPolicy(
            self.save_best,
            self.save_last,
            self.save_interval,
            Path(self.resume_from) if self.resume_from else None,
        )


class Loss(Section):
    auxiliary: float = Field(
        0.1, ge=0, description="分量 L1 均值权重。0 关闭，真实复数数据自动禁用"
    )


class ExperimentConfig(Section):
    experiment: Experiment
    data: Data
    runtime: Runtime = Field(default_factory=Runtime)
    preprocessing: Preprocessing = Field(default_factory=Preprocessing)
    degradation: Degradation = Field(default_factory=Degradation)
    augmentation: Augmentation = Field(default_factory=Augmentation)
    model: Model = Field(default_factory=Model)
    inference: Inference = Field(default_factory=Inference)
    training: Training = Field(default_factory=Training)
    optimizer: Optimizer = Field(default_factory=Optimizer)
    scheduler: Constant | Step | Cosine | Plateau = Field(
        default_factory=Constant, discriminator="name"
    )
    checkpoint: Checkpoint = Field(default_factory=Checkpoint)
    debug: Debug = Field(default_factory=Debug)
    overfit: Overfit = Field(default_factory=Overfit)
    loss: Loss = Field(default_factory=Loss)

    @model_validator(mode="after")
    def resolve_training(self):
        if self.inference.enabled:
            if self.model.name != "ip001" or self.experiment.mode != "train":
                raise ValueError("IP-001 inference requires ip001 and train mode")
            if self.data.central_slices is not None or self.degradation.sampling() != Sampling():
                raise ValueError("IP-001 inference requires full scans, F x2 and full cutoff")
        if self.experiment.mode == "overfit":
            # Freeze every stochastic input choice in the effective config as
            # well as at execution. The original file is retained separately.
            self.data.central_slices = self.overfit.slices_per_case
            self.data.prefetch = False
            self.training.epochs = self.overfit.steps
            self.augmentation = Augmentation(noise_probability=0.0, noise_max=0.0)
            self.degradation.random_scales = []
            self.degradation.random_cutoff = None
            self.degradation.swap_axes = False
            self.preprocessing.degradation_device = "cpu"
            self.debug.model_probes.enabled = False
            self.debug.deep_probes.enabled = False
            self.debug.train_eval.enabled = False
            self.debug.evaluation = EvaluationLog()
            self.debug.augmentation_stats.enabled = False
            if self.debug.prediction_preview.enabled:
                if not self.debug.prediction_preview.train_samples:
                    raise ValueError("overfit previews require train_samples")
                self.debug.prediction_preview.val_samples = 0
                self.debug.prediction_preview.fixed_samples = True
                self.debug.prediction_preview.interval_epochs = (
                    self.overfit.interval_steps
                )
        if self.augmentation.noise_max is None:
            self.augmentation.noise_max = 0.01 if self.data.datasets else 0.0
        if self.augmentation.noise_min > self.augmentation.noise_max:
            raise ValueError("noise_min cannot exceed noise_max")
        if self.checkpoint.resume_from and self.model.init_checkpoint:
            raise ValueError("resume_from and init_checkpoint are mutually exclusive")
        if (
            isinstance(self.scheduler, Cosine)
            and self.scheduler.eta_min > self.optimizer.lr
        ):
            raise ValueError("eta_min cannot exceed lr")
        if (
            isinstance(self.scheduler, Plateau)
            and self.scheduler.min_lr > self.optimizer.lr
        ):
            raise ValueError("min_lr cannot exceed lr")
        if self.runtime.precision() == "fp16" and not self.runtime.device.startswith(
            "cuda"
        ):
            raise ValueError("fp16 requires a CUDA device")
        patch = self.preprocessing.patch_size
        for op in self.degradation.train_operators():
            if patch and (patch % op.sx or patch % op.sy):
                raise ValueError(
                    f"patch_size {patch} must align with training scale [{op.sx}, {op.sy}]"
                )
        return self

    def optimization(self) -> Optimization:
        schedule = self.scheduler.model_dump()
        if isinstance(self.scheduler, Cosine):
            schedule["T_max"] = schedule.pop("t_max")
        return Optimization(
            optimizer=self.optimizer.spec(),
            scheduler=schedule,
            precision=self.runtime.precision(),
            gradient_clip=self.training.gradient_clip,
            deterministic=self.runtime.deterministic,
        )

    def train_config(self) -> TrainConfig:
        return TrainConfig(
            online=OnlinePolicy(
                flip_x=self.augmentation.flip_x_probability,
                flip_y=self.augmentation.flip_y_probability,
                rotate90=self.augmentation.rotate90_probability,
                device=self.preprocessing.degradation_device,
                chunk_slices=self.preprocessing.chunk_slices,
            ),
            seed=self.experiment.seed,
            epochs=self.training.epochs,
            batch_size=self.training.batch_size,
            lr=self.optimizer.lr,
            central=self.data.central_slices,
            patch=self.preprocessing.patch_size,
            auxiliary=self.loss.auxiliary,
            dual_only=self.training.tasks == ["xy"],
            noise_max=self.augmentation.noise_max,
            noise_min=self.augmentation.noise_min,
            noise_probability=self.augmentation.noise_probability,
            random_cutoff=tuple(self.degradation.random_cutoff or ()),
            train_scales=tuple(self.degradation.random_scales),
            swap_axes=self.degradation.swap_axes,
        )
