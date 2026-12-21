"""synthm.adequacy — 标定源充分性预检（结构对齐 gen_bt_sim.adequacy）。

把「短/退化标定源」拦在生成之前。标定源不可用时 `calibrate` 仍可能算出
一组数（例如噪声 sigma≈0 会把合成物变成无噪声确定性信号），这类失效是
静默的，因此先过本预检：

- 硬问题（problems）：非有限统计量 / 全零 / 背景 sigma 退化 / 点数不足；
- 软告警（warnings）：单记录（无法跨记录校验噪声平稳性）/ sigma_cv 偏大 /
  标定源 rms 低于 noisecheck 物理底线（≈0.1）。

单独使用：
    python -m synthm.adequacy <source> --fs 2560 --position-id 1
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

MIN_POINTS = 4096          # 标定记录最少点数（G2 模态签名谱线度量的最小样本量）
SIGMA_FLOOR = 1e-9         # 背景 sigma 退化下限
RMS_PHYS_FLOOR = 0.1       # noisecheck rms_floor(0.01) × int16 满量程 ≈9.994
SIGMA_CV_MAX = 0.5         # 跨记录背景 sigma 变异系数上限


@dataclass
class Adequacy:
    """充分性判定：problems 为空即通过。"""

    source_kind: str = ""
    n_records: int = 0
    n_points: int = 0
    rms: float = 0.0
    sigma: float = 0.0
    sigma_cv: float = 0.0
    kurt: float = 0.0
    crest: float = 0.0
    peak: float = 0.0
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "source_kind": self.source_kind,
            "n_records": self.n_records,
            "n_points": self.n_points,
            "rms": self.rms,
            "sigma": self.sigma,
            "sigma_cv": self.sigma_cv,
            "kurt": self.kurt,
            "crest": self.crest,
            "peak": self.peak,
            "problems": list(self.problems),
            "warnings": list(self.warnings),
        }


def _from_cal(cal) -> dict:
    """只有标定结果时的兜底统计（单记录口径）。"""
    from .guards import _record_stats
    ref = getattr(cal, "reference", None)
    if ref is None or len(ref) == 0:
        return {}
    s = _record_stats(ref)
    return {
        "source_kind": getattr(cal, "source_kind", ""),
        "n_records": 1,
        "n_points": s["n_points"],
        "rms": float(getattr(cal, "overall_rms", s["rms"])),
        "sigma": float(getattr(cal, "background_sigma", s["sigma"])),
        "sigma_cv": 0.0,
        "kurt": s["kurt"],
        "crest": s["crest"],
        "peak": s["peak"],
        "n_channels": 1,
    }


def check(source=None, *, fs: float = 0.0,
          position_id: int | None = None, cal=None,
          prof: dict | None = None,
          sigma_cv_max: float = SIGMA_CV_MAX) -> Adequacy:
    """标定源充分性判定。可复用管道里已算好的 prof，避免重复读盘。"""
    if prof is None:
        if source is not None:
            from .guards import profile
            prof = profile(source, float(fs), position_id)
        elif cal is not None:
            prof = _from_cal(cal)
        else:
            prof = {}
    if not prof:
        return Adequacy(problems=["无法读取标定源或缺少标定参数"])

    rep = Adequacy(
        source_kind=str(prof.get("source_kind", "")),
        n_records=int(prof.get("n_records", 0) or 0),
        n_points=int(prof.get("n_points", 0) or 0),
        rms=float(prof.get("rms", 0.0) or 0.0),
        sigma=float(prof.get("sigma", 0.0) or 0.0),
        sigma_cv=float(prof.get("sigma_cv", 0.0) or 0.0),
        kurt=float(prof.get("kurt", 0.0) or 0.0),
        crest=float(prof.get("crest", 0.0) or 0.0),
        peak=float(prof.get("peak", 0.0) or 0.0),
    )

    finite = all(
        v == v and abs(v) != float("inf")
        for v in (rep.rms, rep.sigma, rep.sigma_cv, rep.kurt, rep.crest,
                  rep.peak))
    if not finite:
        rep.problems.append("标定源含非有限统计量")
    if rep.rms <= 0.0 or rep.peak <= 0.0:
        rep.problems.append("标定源全零或幅值退化（rms/peak = 0）")
    if rep.sigma < SIGMA_FLOOR:
        rep.problems.append(
            f"背景 sigma 退化（{rep.sigma:.3g} ≤ {SIGMA_FLOOR:g}）："
            f"合成会退化为无噪声确定性信号")
    if rep.n_points < MIN_POINTS:
        rep.problems.append(
            f"标定记录仅 {rep.n_points} 点 < {MIN_POINTS} 点，谱线度量不可信")

    if rep.n_records <= 1:
        rep.warnings.append(
            "仅 1 条标定记录：无法跨记录校验背景平稳性（sigma_cv）")
    if rep.sigma_cv > sigma_cv_max:
        rep.warnings.append(
            f"跨记录背景 sigma 变异系数 {rep.sigma_cv:.2f} > {sigma_cv_max:g}，"
            f"噪声非平稳")
    if 0.0 < rep.rms < RMS_PHYS_FLOOR:
        rep.warnings.append(
            f"标定源 rms {rep.rms:.4g} 低于 noisecheck 物理底线 ≈{RMS_PHYS_FLOOR}")
    return rep


def describe(rep: Adequacy, source: str = "") -> str:
    """一行摘要（用于 steps / 日志）。"""
    head = f"{source} " if source else ""
    tail = "PASS" if rep.ok else "REJECT: " + "；".join(rep.problems)
    warn = f" warn={len(rep.warnings)}" if rep.warnings else ""
    return (f"{head}rec={rep.n_records} n={rep.n_points} "
            f"rms={rep.rms:.4g} sigma={rep.sigma:.4g} "
            f"sigma_cv={rep.sigma_cv:.3f}{warn} → {tail}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="标定源充分性预检（非空/非退化/点数/噪声平稳性）")
    ap.add_argument("source", help="标定源（平台 VIB 快照 json 或 parquet）")
    ap.add_argument("--fs", type=float, default=2560.0, help="采样率 Hz")
    ap.add_argument("--position-id", type=int, default=None)
    ap.add_argument("--json", action="store_true", help="输出 JSON 而非文本")
    a = ap.parse_args(argv)

    from .guards import profile
    rep = check(prof=profile(a.source, a.fs, a.position_id))
    if a.json:
        print(json.dumps(rep.as_dict(), ensure_ascii=False, indent=1))
    else:
        print(describe(rep, Path(a.source).name))
        for p in rep.problems:
            print("  - " + p)
        for w in rep.warnings:
            print("  ~ " + w)
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
