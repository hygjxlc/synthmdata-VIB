"""scada_sim：SCADA 时序机理仿真器（synthmdata 工具 4，氧化风机首模板）。

依赖注入约定：synthmdata 与 FDL-engine 平级，运行时把 FDL-engine
仓库根追加到 sys.path 末尾，供 archive 内 `import app.fdl` 复用 FDL 解析器。
注意必须 append 而非 insert(0)：FDL-engine 下也有 tests/ 包，
插到前部会遮蔽 synthmdata/tests，导致 `tests.scada_sim` 导入失败。
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]      # synthmdata 仓库根
_FDL_ROOT = _ROOT.parent / "FDL-engine"          # FDL 解析器所在仓库根
if str(_FDL_ROOT) not in sys.path:
    sys.path.append(str(_FDL_ROOT))

# 生成器代码常量：run.json 的 algorithm.version 与 caliber_ver（口径版本）。
# 生成逻辑/口径变更时递增；不随任务 YAML 变化。
ALGORITHM_VERSION = "1.0.0"
CALIBER_VER = "CS-SCADA-2026-12-17-B"
QUALITY_SCHEMA_VER = "1.1"
