"""task.yaml 加载与校验（pydantic schema，设计 §6）。

窗口与目标校验分两层：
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
    template: Literal["oxidation_fan"] = "oxidation_fan"
    units: list[str] = Field(default=["11", "12", "13"], min_length=1)
    channels: list[str] = ["current", "guide_vane"]


class FaultWindow(BaseModel):
    start_day: float = Field(ge=0)
    duration_days: float = Field(gt=0)


class FaultSpec(BaseModel):
    type: Literal["none", "wear", "surge", "sensor"] = "none"
    severity: Literal["mild", "moderate", "severe"] = "mild"
    target_unit: str = "11"
    signal: Literal["current", "guide_vane"] = "current"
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
        return self


class OperatingSpec(BaseModel):
    duration_days: float = Field(default=30, ge=7, le=180)
    sample_interval_s: int = 60
    start_time: str = "2024-01-01 00:00:00"


class CalibrationSpec(BaseModel):
    source: str
    fdl: str = "fdl_formats/thermal_dcs_oxidation_fan_csv.yaml"
    scale_mode: Literal["phase_b", "phase_a"] = "phase_b"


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
    algorithm: str = "scada_state_machine"
    asset: AssetSpec = AssetSpec()
    fault: FaultSpec = FaultSpec()
    operating: OperatingSpec = OperatingSpec()
    calibration: CalibrationSpec
    synthesis: SynthesisSpec
    posterior: PosteriorSpec = PosteriorSpec()
    output: OutputSpec = OutputSpec()

    @field_validator("task_id")
    @classmethod
    def _task_id_format(cls, v: str) -> str:
        if not _TASK_ID_RE.match(v):
            raise ValueError(
                "task_id 须形如 SYN-SCADA-20260917-001"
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
