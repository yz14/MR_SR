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

from ..models import MODELS
from ..operators import Sampling
from ..training import TrainConfig

PROJECT = Path(__file__).resolve().parents[2]
Text = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
Folder = Annotated[str, StringConstraints(pattern=r"^[\w][\w.-]{0,63}$")]
Factor = Annotated[int, Field(ge=2)]


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Experiment(Section):
    group: Folder = Field(description="方案目录名，例如 IP-001")
    name: Folder = Field(description="组内实验名，例如 baseline")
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

    @model_validator(mode="after")
    def exclusive(self):
        if self.random_scales and self.swap_axes:
            raise ValueError("random_scales and swap_axes are mutually exclusive")
        return self

    def sampling(self) -> Sampling:
        return Sampling(self.family, *self.scale)

    def train_operators(self) -> list[Sampling]:
        if self.random_scales:
            return [
                Sampling(self.family, s, s) for s in dict.fromkeys(self.random_scales)
            ]
        op = self.sampling()
        if self.swap_axes and op.sx != op.sy:
            return [op, Sampling(op.family, op.sy, op.sx)]
        return [op]


class Augmentation(Section):
    noise_max: float | None = Field(
        None,
        ge=0,
        description="相对每张 LR 峰值的高斯噪声标准差上限。0 关闭，null 沿用数据源默认值",
    )


class Backbone(Section):
    width: PositiveInt = Field(32, description="主干特征通道数")
    depth: PositiveInt = Field(4, description="主干残差块数")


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
        return {"name": self.name, **self.params.model_dump()}


class Training(Section):
    epochs: PositiveInt = 1
    batch_size: PositiveInt = Field(1, description="每批切片数")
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
    lr: float = Field(1e-4, gt=0, description="Adam 学习率")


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
    training: Training = Field(default_factory=Training)
    optimizer: Optimizer = Field(default_factory=Optimizer)
    loss: Loss = Field(default_factory=Loss)

    @model_validator(mode="after")
    def resolve_training(self):
        if self.augmentation.noise_max is None:
            self.augmentation.noise_max = 0.01 if self.data.datasets else 0.0
        patch = self.preprocessing.patch_size
        for op in self.degradation.train_operators():
            if patch and (patch % op.sx or patch % op.sy):
                raise ValueError(
                    f"patch_size {patch} must align with training scale [{op.sx}, {op.sy}]"
                )
        return self

    def train_config(self) -> TrainConfig:
        return TrainConfig(
            seed=self.experiment.seed,
            epochs=self.training.epochs,
            batch_size=self.training.batch_size,
            lr=self.optimizer.lr,
            central=self.data.central_slices,
            patch=self.preprocessing.patch_size,
            auxiliary=self.loss.auxiliary,
            dual_only=self.training.tasks == ["xy"],
            noise_max=self.augmentation.noise_max,
            train_scales=tuple(self.degradation.random_scales),
            swap_axes=self.degradation.swap_axes,
        )
