"""task.yaml 加载与校验（pydantic schema，与 scada_sim.task 同构）。

相对 scada_sim 的差异：
- `asset.fan_id`：产物 CSV 的 fanId 恒量列（单机组标识，取标定源 fanId）；
- `fault.type` 增 `bearing_drift`（轴承温升漂移——机理型故障，非传感器故障）；
- `fault.signal` 取语义槽 `power`/`bearing_temp`，而非物理列名。

窗口与目标校验两层（同 scada_sim）：
- FaultSpec：故障类型与参数自洽（none 可省 window；sensor 必填 subtype）；
- TaskConfig：窗口落在运行时长内 + target_unit 在机组清单内。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

_TASK_ID_RE = re.compile(r"^SYN-[A-Z]+-\d{8}-\d{3}$")


class AssetSpec(BaseModel):
    template: Literal["wind_gen_bt"] = "wind_gen_bt"
    units: list[str] = Field(default=["01"], min_length=1)
    channels: list[str] = ["power", "bearing_temp"]
    fan_id: int = Field(default=12613, ge=1)   # 004=12613 / 005=12969


class FaultWindow(BaseModel):
    start_day: float = Field(ge=0)
    duration_days: float = Field(gt=0)


class FaultSpec(BaseModel):
    type: Literal["none", "bearing_drift", "sensor"] = "none"
    severity: Literal["trace", "weak", "mild", "moderate", "severe"] = "mild"
    target_unit: str = "01"
    signal: Literal["power", "bearing_temp"] = "bearing_temp"
    sensor_subtype: Literal["drift", "freeze", "step", "spike"] | None = None
    window: FaultWindow | None = None

    @model_validator(mode="after")
    def _fault_consistency(self) -> "FaultSpec":
        if self.type == "none":
            return self
        if self.window is None:
            raise ValueError(
                "fault.type != 'none' 时 window（start_day/duration_days）必填")
        if self.type == "sensor" and self.sensor_subtype is None:
            raise ValueError("sensor 故障必填 sensor_subtype（drift/freeze/step/spike）")
        if self.type == "bearing_drift" and self.signal != "bearing_temp":
            raise ValueError("bearing_drift 只作用于 bearing_temp 通道")
        return self


class OperatingSpec(BaseModel):
    duration_days: float = Field(default=30, ge=7, le=180)
    sample_interval_s: int = 60
    start_time: str = "2024-01-01 00:00:00"


class CalibrationSpec(BaseModel):
    source: str
    fdl: str = "fdl_formats/wind_gen_bt_csv.yaml"
    scale_mode: Literal["phase_b", "phase_a"] = "phase_b"


class GuardsSpec(BaseModel):
    """七类守卫的可选覆盖（缺省 = 标定推导或现役默认，见 gen_bt_sim.guards）。

    新机型不填也能跑；填了就以 task 为准，来源记进 audit/<task_id>.guards.json。
    """

    # 1 时间常数搜索范围
    tau_min: float | None = None
    tau_max: float | None = None
    tau_steps: int | None = None
    # 2 状态段长上下限
    min_seg: dict[str, int] | None = None
    seg_clip: dict[str, list[float]] | None = None
    # 3 物理上下限与功率拐点
    power_knee: float | None = None
    power_cap: float | None = None
    temp_range: dict[str, float] | None = None      # {lo, hi}，仅记录
    # 4 噪声下限
    off_noise: float | None = None
    sb_temp_jitter: float | None = None
    a1_noise_frac: float | None = None
    # 5 故障幅度档位（可见性折算）
    fault_gain_frac: float | None = None
    # 6 检出阈值
    freeze_hold_min: float | None = None
    # 7 结构闸容差 + 拦截策略
    tv_max: float | None = None
    run_share_min: float | None = None
    strict: bool = False        # False：精度类硬门降级为警告，不中止生成


class SynthesisSpec(BaseModel):
    seed: int


class PosteriorSpec(BaseModel):
    interpreter: str = "noisecheck/.venv/Scripts/python.exe"


class OutputSpec(BaseModel):
    root: str = "synthetic"


class TaskConfig(BaseModel):
    task_id: str
    config_ver: str
    modality: Literal["timeseries"] = "timeseries"
    algorithm: str = "wind_gen_bt_state_machine"
    asset: AssetSpec = AssetSpec()
    fault: FaultSpec = FaultSpec()
    operating: OperatingSpec = OperatingSpec()
    calibration: CalibrationSpec
    synthesis: SynthesisSpec
    guards: GuardsSpec = GuardsSpec()
    posterior: PosteriorSpec = PosteriorSpec()
    output: OutputSpec = OutputSpec()

    @field_validator("task_id")
    @classmethod
    def _task_id_format(cls, v: str) -> str:
        if not _TASK_ID_RE.match(v):
            raise ValueError(
                "task_id 须形如 SYN-SCADA-20261125-001"
                "（SYN-<模态>-<yyyymmdd>-<3位序号>）")
        return v

    @model_validator(mode="after")
    def _window_and_target(self) -> "TaskConfig":
        w = self.fault.window
        if w is not None and w.start_day + w.duration_days > self.operating.duration_days:
            raise ValueError(
                f"故障窗口结束 {w.start_day + w.duration_days} 天超出运行时长 "
                f"{self.operating.duration_days} 天")
        if self.fault.type != "none" and self.fault.target_unit not in self.asset.units:
            raise ValueError(
                f"target_unit={self.fault.target_unit} 不在 asset.units={self.asset.units}")
        return self


def load_task(path: str | Path) -> TaskConfig:
    """读 YAML → TaskConfig（非法字段/缺必填/枚举越界均抛 ValidationError）。"""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return TaskConfig.model_validate(data)
