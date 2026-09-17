"""blade_crack：风机叶片开裂声纹合成工具（synthmdata 工具 2）。

依赖注入约定：synthmdata 与 FDL-engine 平级，运行时把 FDL-engine
仓库根追加到 sys.path 末尾，供 archive 内 `import app.fdl` 复用 FDL 解析器。
注意必须 append 而非 insert(0)：FDL-engine 下也有 tests/ 包，
插到前部会遮蔽 synthmdata/tests，导致 `tests.blade_crack` 导入失败。
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]      # synthmdata 仓库根
_FDL_ROOT = _ROOT.parent / "FDL-engine"          # FDL 解析器所在仓库根
if str(_FDL_ROOT) not in sys.path:
    sys.path.append(str(_FDL_ROOT))
