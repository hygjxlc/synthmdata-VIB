"""scada_sim.validate — 后验校验：subprocess 真调 noisecheck CLI（--dir 本地直检）。

noisecheck CLI 契约（与 blade_crack 同构，已核实）：<interpreter> -m app.cli.noise_check
--dir <目录> --json <报告路径>，cwd 须为 noisecheck 仓库根。报告逐文件明细
files[] = {file, modality, verdict, sampled, checker_version, checked_at, items[]}，
items 仅含 warn/fail 的 CheckItem {check_id, level, metric, value, threshold,
position, disposal, message, name_zh}。

双通过模式（设计 §8，判据 5 检出语义锁定）：
- clean 样本（expected==[]）：全部 CSV 条目 verdict=="pass" → "pass"，否则 "rejected"；
- sensor 样本（expected 非空）：检出项集合 H == expected 中 SCADA_ 前缀项 →
  "expected_hit"（异常是设计语义而非缺陷），否则 "rejected"（拒样留痕）。

validation 副本命名约束（FORMAT_REGISTRY 注册表路由）：文件名须匹配
r"thermal_dcs_oxidation_fan.*\\.csv"（如 thermal_dcs_oxidation_fan_<task_id>.csv），
否则 .csv 回落 RPT 模态、SCADA 检查器不覆盖。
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

    interpreter 按 AIReady 根解析（task.yaml 内为相对路径，noisecheck 与
    synthmdata 平级）；非零退出码抛 RuntimeError（物理闸门不可用=失败）。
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


def evaluate(report_path: str | Path, task: TaskConfig,
             expected: list[str]) -> tuple[str, dict]:
    """解析报告 → (mode, detail)。mode ∈ {"pass","expected_hit","rejected"}。

    detail = {verdict, verdicts, files, detected, expected}。
    报告无 .csv 条目 → ValueError（合成产物未被物理闸门覆盖 = 失败）。
    """
    doc = json.loads(Path(report_path).read_text(encoding="utf-8"))
    hits = [f for f in doc.get("files", [])
            if str(f.get("file", "")).lower().endswith(".csv")]
    if not hits:
        raise ValueError("noisecheck 报告未覆盖 .csv 文件（合成产物未过闸门）")
    own = [f for f in hits if str(task.task_id) in str(f.get("file", ""))]
    if own:                                   # 同目录他样兜底：优先本任务副本
        hits = own

    detected = sorted({str(it.get("check_id"))
                       for f in hits for it in (f.get("items") or [])
                       if it.get("check_id")})
    exp_scada = sorted({str(x) for x in expected
                        if str(x).startswith("SCADA_")})
    verdicts = sorted({str(f.get("verdict")) for f in hits})
    detail = {"verdict": hits[0].get("verdict"), "verdicts": verdicts,
              "files": [f.get("file") for f in hits],
              "detected": detected, "expected": exp_scada}
    if not exp_scada:                         # clean：闸门全 pass 才通过
        return ("pass", detail) if set(verdicts) <= {"pass"} \
            else ("rejected", detail)
    return ("expected_hit", detail) if detected == exp_scada \
        else ("rejected", detail)
