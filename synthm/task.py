"""task.yaml 加载与校验（pydantic schema）。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from .interference import InterferenceSpec

_TASK_ID_RE = re.compile(r"^SYN-[A-Z]+-\d{8}-\d{3}$")


class BearingSpec(BaseModel):
    n_balls: int = Field(gt=0)
    ball_diameter_mm: float = Field(gt=0.0)
    pitch_diameter_mm: float = Field(gt=0.0)
    contact_angle_deg: float = 0.0


class FaultSpec(BaseModel):
    """故障规格。

    三个演进点（相对 CWRU 口径）：
    - `severity_mm` 变可选：缺陷物理尺寸现场量不到，现实中不可得。
    - `severity_band` 取代它：用实测峭度分档（P50/P75/P90 与极端值）
      作为可测的严重度标尺。
    - `characteristic_order`：实测反解出的阶次（如 BPFO = 12 阶）。
      给定后绕过轴承几何，因为 n 与 d/D 在单方程下不可分离，而合成
      只需要频率。

    EC 族（ec_electrical_control）复用 `severity_band` 分档，但 `location`
    不参与——EC 的位置语义由 `ec.subtype` 表达。
    """

    location: Literal["inner_race", "outer_race", "ball"] | None = None
    severity_mm: float | None = Field(default=None, gt=0.0)
    severity_band: Literal["healthy", "light", "moderate", "severe"] | None = None
    characteristic_order: float | None = Field(default=None, gt=0.0)
    modulation_index: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _severity_required(self):
        if self.severity_mm is None and self.severity_band is None:
            raise ValueError("severity_mm 与 severity_band 至少给一个")
        return self


class ECSpec(BaseModel):
    """EC（电气与控制信号异常）族规格。

    与 B 族互斥：EC 不需要轴承几何，B 族不需要 subtype。两者共用同一条
    五步链路（标定 → 生成 → 闸门 → 后验 → 归档）。

    subtype 的物理含义见 models/electrical.py：
      electrical — 转子/滑环/定子回路，运行态 1× 载波主导
      switch     — 接近开关/键相通道，停机态直流偏置
      comm       — 控制通讯中断后的零阶保持（无实测正例）
    """

    subtype: Literal["electrical", "switch", "comm"] = "electrical"
    rotation_rpm: float | None = Field(default=None, ge=0.0)
    bias_ratio: float | None = Field(default=None, ge=0.0)
    dominance: float | None = Field(default=None, ge=0.0, le=2.0)
    beat_hz: float | None = Field(default=None, ge=0.0)
    hold_frac: float | None = Field(default=None, ge=0.0, le=0.9)


class ModeSpec(BaseModel):
    """多故障模态规格（加性扩展，替代 B 族的 bearing.fault 组合）。

    七类模态见 models/machinery.py：GD/UB/AL/BL 为经典旋转机械振动故障，
    FP/VS/LB 为次级但已有真实数据的模态。主频由转频 × 模态阶次决定：
      GD = gear_teeth × fr、FP = blade_count × fr、
      UB = 1×、AL = 2×、BL = 0.5×、LB = whirl_order×、VS 无主频。
    """

    mode: Literal["GD", "UB", "AL", "BL", "FP", "VS", "LB"]
    gear_teeth: int | None = Field(default=None, gt=0)
    blade_count: int | None = Field(default=None, gt=0)
    sideband_order: float = Field(default=1.0, gt=0.0, le=4.0)
    whirl_order: float = Field(default=0.45, gt=0.0, lt=0.5)
    channel_fault: Literal["dc_offset", "flatline", "dropout", "spike"] | None = None
    target_dominance: float | None = Field(default=None, ge=0.0, le=1.0)
    modulation_index: float | None = Field(default=None, ge=0.0, le=1.0)
    anomaly_target: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _mode_required(self):
        if self.mode == "GD" and (self.gear_teeth is None
                                   or self.gear_teeth < 5):
            raise ValueError("GD 模态必须给 gear_teeth ≥ 5")
        if self.mode == "FP" and (self.blade_count is None
                                   or self.blade_count < 2):
            raise ValueError("FP 模态必须给 blade_count ≥ 2")
        if self.mode == "VS" and self.channel_fault is None:
            self.channel_fault = "dc_offset"
        return self


class GuardsSpec(BaseModel):
    """守卫覆盖项（参考 gen_bt_sim.guards 的 task > derived > default 口径）。

    这里只放可由任务显式覆盖的项，其余守卫值由标定源统计与模态严重度表
    推导，最终解析结果留痕在 audit/<task_id>.guards.json。
    """

    strict: bool = False
    target: float | None = Field(default=None, ge=0.0)
    modulation_index: float | None = Field(default=None, ge=0.0, le=1.0)
    snr_db: float | None = None
    tolerance: float | None = Field(default=None, gt=0.0, le=1.0)
    sideband_min: float | None = Field(default=None, ge=0.0, le=1.0)
    peak_limit_v: float | None = Field(default=None, gt=0.0)


class OperatingSpec(BaseModel):
    """运行工况。

    `shaft_rpm` 允许取 0：EC 开关型（接近开关 / 键相通道故障）是停机态
    异常，转速本就是 0。B 族仍要求 >0，由 `TaskConfig._family_required`
    把关，而不是把这个约束挂在字段上。
    """

    shaft_rpm: float = Field(ge=0.0)
    sample_rate_hz: int = Field(gt=0)
    duration_s: float = Field(gt=0.0)


class CalibrationSpec(BaseModel):
    """标定源。snapshot 源必须给 position_id（同一快照 8 测点 × 3 档采样率）。

    `resonance_hz` 可显式锁定共振带，否则按标定源 FFT 高频峰自动取。
    """

    source: str
    fdl: str
    position_id: int | None = None
    resonance_hz: float | None = Field(default=None, gt=0.0)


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


class AcquisitionSpec(BaseModel):
    """G1 采集链路规格。enabled=False 时行为与旧任务完全一致。

    bits / full_scale_v 留空则从标定源波形反推；指定则可覆盖（例如强制
    模拟 11 bit 的前端，即使标定源是 16 bit 的 CWRU 数据）。
    """

    enabled: bool = False
    bits: int | None = Field(default=None, ge=4, le=24)
    full_scale_v: float | None = Field(default=None, gt=0.0)
    dither_lsb: float = Field(default=0.0, ge=0.0)


class BaselineSpec(BaseModel):
    """G3/G4 闸门的逐通道基线来源（hn_vib_features.py 的 features.json）。"""

    features_json: str
    stem: str | None = None


class TaskConfig(BaseModel):
    task_id: str
    config_ver: str
    modality: Literal["vibration"]
    algorithm: Literal["bearing_impact_response",
                       "ec_electrical_control",
                       "rotating_machinery_fault"] = "bearing_impact_response"
    # B 族必填、EC/多模态族可省——由 _family_required 校验，而不是靠字段必填
    bearing: BearingSpec | None = None
    ec: ECSpec | None = None
    mode: ModeSpec | None = None
    guards: GuardsSpec | None = None
    fault: FaultSpec
    operating: OperatingSpec
    calibration: CalibrationSpec
    synthesis: SynthesisSpec
    posterior: PosteriorSpec
    output: OutputSpec
    acquisition: AcquisitionSpec = Field(default_factory=AcquisitionSpec)
    interference: InterferenceSpec = Field(default_factory=InterferenceSpec)
    baseline: BaselineSpec | None = None

    @model_validator(mode="after")
    def _family_required(self):
        """按算法族校验各自必填项：B 族要轴承几何，EC 族要子模式。"""
        if self.algorithm == "bearing_impact_response":
            if self.bearing is None:
                raise ValueError("bearing_impact_response 必须给 bearing 几何")
            if self.fault.location is None:
                raise ValueError("bearing_impact_response 必须给 fault.location")
            # 冲击模型的冲击重复率 = 阶次 × 转频，转频为 0 时模型无意义
            if self.operating.shaft_rpm <= 0.0:
                raise ValueError(
                    "bearing_impact_response 要求 operating.shaft_rpm > 0")
        elif self.algorithm == "ec_electrical_control":
            if self.ec is None:
                raise ValueError("ec_electrical_control 必须给 ec 段")
        else:
            if self.mode is None:
                raise ValueError("rotating_machinery_fault 必须给 mode 段")
            if self.operating.shaft_rpm <= 0.0:
                raise ValueError(
                    "rotating_machinery_fault 要求 operating.shaft_rpm > 0")
        return self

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
