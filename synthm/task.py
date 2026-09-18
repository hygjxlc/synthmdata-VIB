"""task.yaml 加载与校验（pydantic schema）。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

_TASK_ID_RE = re.compile(r"^SYN-[A-Z]+-\d{8}-\d{3}$")


class BearingSpec(BaseModel):
    n_balls: int = Field(gt=0)
    ball_diameter_mm: float = Field(gt=0.0)
    pitch_diameter_mm: float = Field(gt=0.0)
    contact_angle_deg: float = 0.0


class FaultSpec(BaseModel):
    location: Literal["inner_race", "outer_race", "ball"]
    severity_mm: float = Field(gt=0.0)


class OperatingSpec(BaseModel):
    shaft_rpm: float = Field(gt=0.0)
    sample_rate_hz: int = Field(gt=0)
    duration_s: float = Field(gt=0.0)


class CalibrationSpec(BaseModel):
    source: str
    fdl: str


class SynthesisSpec(BaseModel):
    seed: int
    jitter_pct: float = 0.0
    snr_db: float = 20.0
    harmonics: int = 3


class PosteriorSpec(BaseModel):
    interpreter: str
    cli: str


class OutputSpec(BaseModel):
    root: str = "synthetic"


class TaskConfig(BaseModel):
    task_id: str
    config_ver: str
    modality: Literal["vibration"]
    algorithm: str = "bearing_impact_response"
    bearing: BearingSpec
    fault: FaultSpec
    operating: OperatingSpec
    calibration: CalibrationSpec
    synthesis: SynthesisSpec
    posterior: PosteriorSpec
    output: OutputSpec

    @field_validator("task_id")
    @classmethod
    def _task_id_format(cls, v: str) -> str:
        if not _TASK_ID_RE.match(v):
            raise ValueError(
                "task_id 须形如 SYN-VIB-20260916-001"
                "（SYN-<模态>-<yyyymmdd>-<3位序号>）")
        return v


def load_task(path: str | Path) -> TaskConfig:
    """读 YAML → TaskConfig（非法字段 / 缺必填 / 枚举越界均抛 ValidationError）。"""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return TaskConfig.model_validate(data)
