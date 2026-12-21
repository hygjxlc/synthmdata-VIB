"""gen_bt_sim.adequacy — 标定源充分性预检（拦截 C 级短样本的静默退化）。

实测（2026-12-11，`data/hn_fdl_by_fault/WP-GEN-BT/sample` 的单日样例）：
把 1 天 PRM（1440 行）喂给 `calibrate` **不会报错**，但

- `power_diff_std` / `bt_diff_std` 退化为 **0.000**（差分池不足 → 合成信号分钟级
  抖动被完全抹平，产物"过分光滑"，却仍能通过结构锚点与规则自检）；
- 长运行段（≥ `_MIN_SEG["H"]`=120 min）只剩 3 条（91 天源有 120 / 123 条），
  `run_len_p` 上界 374 min（91 天源 2071 / 1093 min）；
- `bt_run_p50` 落在 93.87 ℃（91 天源 51.47 / 41.43 ℃）——单日恰好全在高温段。

这类失效是**静默**的：下游拿到的是"通过全部硬门"的假数据。所以标定后必须先过
本预检，四项任一不达标即拒样，并提示把标定源补到 ≥30 天（≈4.3 万行）。

单独使用（不需要跑五步闭环）：
    python -m gen_bt_sim.adequacy sample_real_out/wind_gen_bt_004.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

MIN_DAYS = 30.0          # 标定源最少天数（平台日文件 1440 行/天口径）
MIN_LONG_SEGS = 20       # ≥120 min 长运行段最少条数（004=120 / 005=123 / 单日源=3）
MIN_STATE_SHARE = 0.01   # H/L/- 三态各自最低占比（状态机要能学到三态转移）
MIN_DIFF_STD = 1e-6      # 差分波动下限（0 即"零抖动"退化）


@dataclass
class Adequacy:
    """充分性判定：problems 为空即通过。"""

    days: float
    n_long_seg: int
    shares: dict[str, float]
    power_diff_std: float
    bt_diff_std: float
    run_len_p: list[float] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict:
        return {"ok": self.ok, "days": round(self.days, 1),
                "n_long_seg": self.n_long_seg,
                "shares": {k: round(v, 4) for k, v in self.shares.items()},
                "power_diff_std": self.power_diff_std,
                "bt_diff_std": self.bt_diff_std,
                "run_len_p": [round(x, 1) for x in self.run_len_p],
                "problems": list(self.problems)}


def check(cal, min_days: float = MIN_DAYS) -> Adequacy:
    """按标定量判定标定源是否足以支撑 30 天合成（不读原始数据）。"""
    days = cal.rows / 1440.0
    lens = list(cal.lens.get("H") or [])
    shares = {k: float(v) for k, v in (cal.shares or {}).items()}
    rep = Adequacy(days=days, n_long_seg=len(lens), shares=shares,
                   power_diff_std=float(cal.power_diff_std),
                   bt_diff_std=float(cal.bt_diff_std),
                   run_len_p=list((cal.reference or {}).get("run_len_p") or []))

    if days < min_days:
        rep.problems.append(
            f"标定源仅 {days:.1f} 天 < {min_days:.0f} 天（rows={cal.rows}）")
    if len(lens) < MIN_LONG_SEGS:
        rep.problems.append(
            f"≥120min 长运行段仅 {len(lens)} 条 < {MIN_LONG_SEGS} 条，段长分布不可信")
    thin = [k for k in ("H", "L", "-") if shares.get(k, 0.0) < MIN_STATE_SHARE]
    if thin:
        rep.problems.append(
            "三态覆盖不足：" + "、".join(f"{k}={shares.get(k, 0.0):.4f}" for k in thin))
    if rep.power_diff_std < MIN_DIFF_STD:
        rep.problems.append("power_diff_std≈0：功率分钟级波动退化（合成会过分光滑）")
    if rep.bt_diff_std < MIN_DIFF_STD:
        rep.problems.append("bt_diff_std≈0：轴承温度分钟级波动退化")
    return rep


def describe(rep: Adequacy, source: str = "") -> str:
    """一行摘要（用于 steps / 日志）。"""
    head = f"{source} " if source else ""
    tail = "PASS" if rep.ok else "REJECT: " + "；".join(rep.problems)
    return (f"{head}days={rep.days:.0f} long_seg={rep.n_long_seg} "
            f"diff_std={rep.power_diff_std:.3f}/{rep.bt_diff_std:.4f} → {tail}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="标定源充分性预检（≥30 天 / 长段 / 三态 / 差分波动）")
    ap.add_argument("source", help="标定源 parquet")
    ap.add_argument("--min-days", type=float, default=MIN_DAYS)
    ap.add_argument("--json", action="store_true", help="输出 JSON 而非文本")
    a = ap.parse_args(argv)
    from .calibrate import calibrate

    cal = calibrate(a.source)
    rep = check(cal, a.min_days)
    if a.json:
        print(json.dumps(rep.as_dict(), ensure_ascii=False, indent=1))
    else:
        print(describe(rep, Path(a.source).name))
        for p in rep.problems:
            print("  - " + p)
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
