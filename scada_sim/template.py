"""scada_sim.template — 设备模板注册表（首版 oxidation_fan）。

模板把「通道语义 → 物理列名 / 量程 / 阈值」从生成逻辑中解耦：calibrate、
signals、faults、writeback、features 均经模板取列名与量程；换设备只需新增
模板项（可插拔关键，设计 §4.2）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

# 通道语义固定序：每台机组的 (current, guide_vane)
CHANNELS = ("current", "guide_vane")


@dataclass(frozen=True)
class DeviceTemplate:
    name: str
    units: list[str]
    columns: dict[str, dict[str, str]]        # unit → {channel: 物理列名}
    ranges: dict[str, tuple[float, float]]    # channel → (lo, hi)
    run_threshold: float = 100.0
    off_threshold: float = 1.0

    def data_columns(self) -> list[str]:
        """6 数据列（按 units × CHANNELS 展开，与 X 的列序一致）。"""
        return [self.columns[u][c] for u in self.units for c in CHANNELS]

    def channel_index(self, unit: str, channel: str) -> int:
        """(unit, channel) 在 X（n×6）中的列索引。"""
        return self.units.index(unit) * len(CHANNELS) + CHANNELS.index(channel)

    def range_of(self, channel: str) -> tuple[float, float]:
        return self.ranges[channel]

    def span_of(self, channel: str) -> float:
        lo, hi = self.ranges[channel]
        return hi - lo


_OXIDATION_FAN = DeviceTemplate(
    name="oxidation_fan",
    units=["11", "12", "13"],
    columns={
        "11": {"current": "60HTG11CF001-1.UNIT6@W6",
               "guide_vane": "60HTG11CG001.UNIT6@W6"},
        "12": {"current": "60HTG12CF001-1.UNIT6@W6",
               "guide_vane": "60HTG12CG001.UNIT6@W6"},
        "13": {"current": "60HTG13CF001-1.UNIT6@W6",
               "guide_vane": "60HTG13CG001.UNIT6@W6"},
    },
    ranges={"current": (0.0, 16500.0), "guide_vane": (-2.0, 102.0)},
)

TEMPLATES: dict[str, DeviceTemplate] = {_OXIDATION_FAN.name: _OXIDATION_FAN}


def get_template(name: str) -> DeviceTemplate:
    """按名取模板；未注册抛 KeyError（附可用清单）。"""
    if name not in TEMPLATES:
        raise KeyError(f"未注册设备模板 {name!r}；可用：{sorted(TEMPLATES)}")
    return TEMPLATES[name]
