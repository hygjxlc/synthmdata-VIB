"""gen_bt_sim — 风电发电机轴承温度（GEN-BT）工艺参数合成包。

与 `synthm`（VIB）/ `scada_sim`（火电 DCS）平级，遵循同一五步流程：
①规则注入 → ②标定+生成（含硬门）→ ③后验真调 noisecheck → ④标志评分 → ⑤归档三件套。

设备：单机组风电发电机（华能平台 ZD-WP-RM-FL-GEN-BT-004/005）。
通道：power（有功功率 BP）主 / bearing_temp（发电机轴承温度 BT）副。
"""
from __future__ import annotations

# 生成器代码常量：run.json 的 algorithm.version 与 caliber_ver（口径版本）。
# 生成逻辑/口径变更时递增；不随任务 YAML 变化。
ALGORITHM_VERSION = "1.0.0"
CALIBER_VER = "CS-GENBT-2026-12-17-B"
QUALITY_SCHEMA_VER = "1.1"

__all__ = ["run"]


def __getattr__(name: str):
    """惰性导出 run（避免子模块未就绪时 import 包即失败）。"""
    if name == "run":
        from .pipeline import run
        return run
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
