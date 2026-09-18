"""synthmdata 数据合成工具集：振动机理合成（工具 1）。

依赖注入约定：synthmdata 与 FDL-engine 平级，运行时把 FDL-engine
仓库根插入 sys.path，供 archive/writeback 内 `import app.fdl` 复用
FDL 解析器（FDL-engine 无打包配置，不做 pip 安装）。
"""
from __future__ import annotations

import sys
from pathlib import Path

# synthmdata 仓库根（fdl_formats/sample_real_out/output root 定位基）
_ROOT = Path(__file__).resolve().parents[1]
# FDL-engine 仓库根（sys.path 注入目标；与 synthmdata 平级约定）
_FDL_ROOT = _ROOT.parent / "FDL-engine"

if str(_FDL_ROOT) not in sys.path:
    sys.path.insert(0, str(_FDL_ROOT))
