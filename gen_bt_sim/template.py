"""gen_bt_sim.template — 风电发电机轴承温度（GEN-BT）设备模板。

与 scada_sim.template 同构（可插拔设备描述），差异在语义槽与设备数：

- 主信号槽 `power`        → 有功功率 BP (kW)；运行判据 = BP > run_threshold；
- 副信号槽 `bearing_temp` → 发电机轴承温度 BT (℃)；热响应 = f(功率, 热惯性)；
- 伴随通道 `wind`(A1 风速) / `bt2`(BS) / `bt3`(BU) 仅按相关性生成、不参与后验检查。

标定依据（data/hn_cases/_PROFILE.md + .tmp/_genbt_profile.json）：
- 004 繁峙 035#（fanId=12613）：run_mu=1386.8 kW、BT run_p50=51.47 ℃、斜率 0.0236 ℃/kW；
- 005 宁武东马坊 007#（fanId=12969）：run_mu=1472.2 kW、BT run_p50=41.43 ℃、斜率 0.0372 ℃/kW；
两组均为 1 分钟采样 × 91 天、UTF-8 BOM CSV、**单机组**时序（fanId 恒量）。

设计取舍（相对 scada_sim 的三条硬假设）：
1. 单机组 → 无「三台联合 regime」层，状态机退化为单链三态（RUN/STANDBY/OFF），
   结构锚点判据相应退化为单链三态占比 TV（键集 {"H","L","-"}）；
2. 列名无 `HTG{unit}CF001` 命名 → 通道一律按模板列名查找，不做正则推断；
3. 原始 CSV 为 UTF-8 BOM（非 GBK）→ 写回编码由 CsvFormat 声明，不复刻 GBK。
"""
from __future__ import annotations

from dataclasses import dataclass, field

# 语义槽：主信号（运行判据）/ 副信号（热响应）
CHANNELS = ("power", "bearing_temp")

# 产物数据列（顺序 = CSV 表头顺序；不含 fanId / timestamp 前缀列）
DATA_COLUMNS = ["A1", "BP", "BS", "BT", "BU"]


@dataclass(frozen=True)
class DeviceTemplate:
    """单机组风电发电机设备模板（units 保留列表形态，与 scada_sim 同构便于复用原语）。"""

    name: str
    units: list[str]
    # unit → {语义槽: 物理列名}
    columns: dict[str, dict[str, str]]
    # 语义槽 → 物理量程 (lo, hi)（noisecheck RANGE 口径）
    ranges: dict[str, tuple[float, float]]
    # 伴随通道：语义键 → 物理列名（仅生成，不检查）
    companion: dict[str, str] = field(default_factory=dict)
    run_threshold: float = 100.0     # BP > 100 kW = 运行态（占实测定时标的 64%~82%）
    off_threshold: float = 1.0       # BP ≤ 1 kW = 停机态
    separate_companions: list[str] = field(default_factory=list)

    def data_columns(self) -> list[str]:
        """CSV 数据列（不含 fanId / timestamp）。"""
        return list(DATA_COLUMNS)

    def channel_index(self, unit: str, channel: str) -> int:
        """语义槽 → X 列下标（按物理列名在 DATA_COLUMNS 中的位置定位）。"""
        col = self.columns[unit][channel]
        return self.data_columns().index(col)

    def companion_index(self, key: str) -> int:
        """伴随通道语义键 → X 列下标。"""
        return self.data_columns().index(self.companion[key])

    def all_channel_indices(self) -> dict[str, int]:
        """{物理列名: 下标} —— 生成层按列名写入，避免位置硬编码。"""
        cols = self.data_columns()
        return {c: i for i, c in enumerate(cols)}


GEN_BT = DeviceTemplate(
    name="wind_gen_bt",
    units=["01"],
    columns={"01": {"power": "BP", "bearing_temp": "BT"}},
    ranges={"power": (0.0, 2600.0),          # 实测 max 1849.6 × 1.4 裕度
            "bearing_temp": (-40.0, 150.0)},  # 风机轴承温度物理域
    companion={"wind": "A1", "bt2": "BS", "bt3": "BU"},
    separate_companions=["BS", "BU"],
)

TEMPLATES = {GEN_BT.name: GEN_BT}


def get_template(name: str) -> DeviceTemplate:
    """按名取模板；未知 → KeyError（fail fast，禁止静默回落首模板）。"""
    if name not in TEMPLATES:
        raise KeyError(f"未知设备模板 {name!r}（已注册：{sorted(TEMPLATES)}）")
    return TEMPLATES[name]
