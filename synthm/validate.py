"""后验校验：subprocess 真调 noisecheck CLI（--dir 本地直检），解析 verdict。

命令形态（已核实 noisecheck CLI 契约）：<interpreter> -m app.cli.noise_check
--dir <目录> --json <报告路径>，cwd 须为 noisecheck 仓库根（CLI 内部
from app.core 导入依赖 cwd 入 sys.path）。报告逐文件明细：
files[] = {file, modality, verdict, ...}，verdict ∈ {pass, warning, fail}。
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .task import TaskConfig

_ROOT = Path(__file__).resolve().parents[1]  # synthmdata 仓库根
_CMD_TIMEOUT_S = 300


def noisecheck_root() -> Path:
    """noisecheck 仓库根（synthmdata 平级目录，subprocess 工作目录）。"""
    return _ROOT.parent / "noisecheck"


def run_noisecheck(task: TaskConfig, target_dir: str | Path,
                   report_path: str | Path) -> Path:
    """在 target_dir 上直检并写 --json 明细报告，返回报告路径。

    interpreter 按 AIReady 根解析（task.yaml 内为相对路径，
    noisecheck 与 synthmdata 平级）；
    非零退出码抛 RuntimeError（带 stderr 摘要），即"物理闸门不可用=失败"。
    """
    interpreter = (_ROOT.parent / task.posterior.interpreter).resolve()
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(interpreter), "-m", "app.cli.noise_check",
           "--dir", str(target_dir), "--json", str(report_path)]
    proc = subprocess.run(cmd, cwd=str(noisecheck_root()),
                          capture_output=True, text=True,
                          encoding="utf-8", errors="replace",
                          timeout=_CMD_TIMEOUT_S)
    if proc.returncode != 0:
        raise RuntimeError(
            f"noisecheck 退出码 {proc.returncode}: {proc.stderr.strip()[:500]}")
    return report_path


def parse_verdict(report_path: str | Path) -> tuple[str, dict]:
    """解析 --json 报告：取第一个 .bin 文件的 verdict。

    报告为空 / 无 .bin 条目 → ValueError（合成产物未被物理闸门覆盖 = 失败）。
    """
    doc = json.loads(Path(report_path).read_text(encoding="utf-8"))
    hits = [f for f in doc.get("files", [])
            if f.get("file", "").lower().endswith(".bin")]
    if not hits:
        raise ValueError("noisecheck 报告未覆盖 .bin 文件（合成产物未过闸门）")
    return hits[0]["verdict"], doc
