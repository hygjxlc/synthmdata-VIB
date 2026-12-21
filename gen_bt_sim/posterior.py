"""gen_bt_sim.posterior — ③ 后验真调 noisecheck（声明式通道注册 + 双通过模式）。

与 `scada_sim.validate` 的差异**只有一处**：子进程注入 `FDL_FORMATS_DIR`，
指向 `synthmdata/fdl_formats/`——noisecheck 才能按 format 名
（`csv_scada:wind_gen_bt_csv`）精确加载声明式通道布局；否则回退内置镜像、
布局分支不可达。

双通过模式判据（复用 `scada_sim.validate.evaluate`）：
- clean 样本：产物 CSV 全部 verdict=="pass" → "pass"，否则 "rejected"；
- 故障样本：检出项集合 == expected 中 SCADA_ 前缀项 → "expected_hit"，否则
  "rejected"（拒样留痕，不中断流程）。
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from scada_sim.validate import evaluate, noisecheck_root

__all__ = ["run_noisecheck", "evaluate", "noisecheck_root"]

_ROOT = Path(__file__).resolve().parents[1]        # synthmdata 根
_CMD_TIMEOUT_S = 300


def formats_dir() -> Path:
    """声明式 FDL 格式目录（noisecheck 按 format 名加载的搜索根）。"""
    return _ROOT / "fdl_formats"


def run_noisecheck(task, target_dir: str | Path, report_path: str | Path) -> Path:
    """在 target_dir 上直检并写 --json 明细报告，返回报告路径。

    非零退出码抛 RuntimeError（物理闸门不可用 = 失败）；
    env 注入 `FDL_FORMATS_DIR` 是 GEN-BT 声明的必要条件。
    """
    interpreter = (_ROOT.parent / task.posterior.interpreter).resolve()
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(interpreter), "-m", "app.cli.noise_check",
           "--dir", str(target_dir), "--json", str(report_path)]
    env = dict(os.environ)
    env["FDL_FORMATS_DIR"] = str(formats_dir())
    proc = subprocess.run(cmd, cwd=str(noisecheck_root()), env=env,
                          capture_output=True, text=True,
                          encoding="utf-8", errors="replace",
                          timeout=_CMD_TIMEOUT_S)
    if proc.returncode != 0:
        raise RuntimeError(
            f"noisecheck 退出码 {proc.returncode}: {proc.stderr.strip()[:500]}")
    return report_path
