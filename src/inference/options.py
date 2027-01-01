"""Inference settings stay outside the trainable model specification."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Inference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    s6: bool = Field(False, description="IP-001 整例推理，逐层过渡归一化并调整高频幅度")
    smooth: bool = Field(
        False, description="用冻结的 smooth 校正器预测低频场，使用整例 LR 峰值"
    )
    smooth_checkpoint: str | None = Field(
        None, pattern=r"\S", description="冻结校正器权重路径"
    )
    smooth_sha256: str | None = Field(
        None, pattern="^[a-f0-9]{64}$", description="冻结权重文件的 SHA-256"
    )
    b6_5: bool = Field(
        False, description="对 smooth 场进行 B6-5 双风险减量及独立层间平滑"
    )
    directional_windows: bool = Field(
        False, description="极暗区额外限幅，xy 中窗，x/y 宽窗"
    )
    d100: bool = Field(False, description="仅 xy 对中窗扣减场再平滑两次并恢复每层均值")

    @property
    def enabled(self) -> bool:
        return self.s6 or self.smooth

    @model_validator(mode="after")
    def dependencies(self):
        if self.smooth and not (self.smooth_checkpoint and self.smooth_sha256):
            raise ValueError("smooth requires smooth_checkpoint and smooth_sha256")
        if (self.b6_5 or self.directional_windows) and not self.smooth:
            raise ValueError("b6_5 and directional_windows require smooth")
        if self.d100 and not self.directional_windows:
            raise ValueError("d100 requires directional_windows")
        return self
