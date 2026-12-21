"""gen_bt_sim.multisource — 多源标定扫描 + N×N 结构锚点交叉矩阵。

把「一个案例一份 parquet、逐案手工标定」改成一次扫全族：

1. 扫 `--scan` 下的案例目录（`ZD-WP-RM-FL-GEN-BT-\\d{3}`，含日 CSV）；
2. 按需 ingest 成 `sample_real_out/wind_gen_bt_<NNN>.parquet`（默认只补缺）；
3. 逐源标定 + 充分性预检（`gen_bt_sim.adequacy`），列出天数/长段/差分波动/判定；
4. `--matrix` 时对「被判数据 × 参考口径」全组合跑 `pipeline.structure_verdict`，
   同时给 `archive.dist_alignment` 的对齐读数。

实测结论（004/005 两源，2026-12）：矩阵对角线 PASS、非对角线 REJECT，
连实测数据本身换个参考口径也被判不合格 —— 结构锚点 TV 是「本机组的习惯」，
不是「物理不可能」，跨机组验收口径不可移植。

用法：
    python -m gen_bt_sim.multisource --scan ../data/hn_cases
    python -m gen_bt_sim.multisource --scan ../data/hn_cases --matrix
    python -m gen_bt_sim.multisource --cases ZD-WP-RM-FL-GEN-BT-006 --ingest
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from scada_sim.calibrate import _states_of
from . import adequacy
from .archive import dist_alignment
from .calibrate import _fill, calibrate
from .ingest import ingest
from .pipeline import structure_verdict
from .template import DATA_COLUMNS, get_template

_ROOT = Path(__file__).resolve().parents[1]     # synthmdata 根
_REAL_OUT = _ROOT / "sample_real_out"
_CASE_RE = re.compile(r"^ZD-WP-RM-FL-GEN-BT-(\d{3})$")


def parquet_of(case_no: str) -> Path:
    """案例编号 → 约定 parquet 路径（NNN 取后三位）。"""
    m = _CASE_RE.match(case_no)
    if not m:
        raise ValueError(f"不是 GEN-BT 案例编号：{case_no}")
    return _REAL_OUT / f"wind_gen_bt_{m.group(1)}.parquet"


def discover(scan_root: Path) -> list[tuple[str, Path]]:
    """扫描含日 CSV 的 GEN-BT 案例目录。"""
    out: list[tuple[str, Path]] = []
    for d in sorted(scan_root.iterdir()):
        if not d.is_dir() or not _CASE_RE.match(d.name):
            continue
        if any(d.glob("*.csv")):
            out.append((d.name, d))
    return out


def ensure_parquet(case_no: str, case_dir: Path, do_ingest: bool) -> bool:
    """parquet 缺失（或日 CSV 更新）时才 ingest；返回是否可用。"""
    dst = parquet_of(case_no)
    if dst.exists():
        stale = max((p.stat().st_mtime for p in case_dir.glob("*.csv")), default=0)
        if not do_ingest or stale <= dst.stat().st_mtime:
            return True
    if not do_ingest:
        return dst.exists()
    profile = dst.with_suffix(".profile.json")
    ingest(case_dir, dst, profile)
    print(f"  [ingest] {case_no} → {dst.relative_to(_ROOT)}")
    return True


def load_X(p: Path, tpl) -> np.ndarray:
    """按模板列序取 5 列并线性插值补 NaN（NaN 会切碎 RUN 段、把中位变 NaN）。"""
    t = pq.read_table(str(p), columns=DATA_COLUMNS)
    return np.column_stack([
        _fill(np.asarray(t.column(c).to_numpy(zero_copy_only=False), dtype=np.float64))
        for c in DATA_COLUMNS])


def states_of(p: Path, tpl) -> np.ndarray:
    return _states_of(load_X(p, tpl)[:, tpl.channel_index("01", "power")])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="多源标定扫描 + 结构锚点交叉矩阵")
    ap.add_argument("--scan", default=str(_ROOT.parent / "data" / "hn_cases"),
                    help="案例根目录（默认 AIReady/data/hn_cases）")
    ap.add_argument("--cases", nargs="*", default=None, help="显式指定案例编号（忽略 --scan）")
    ap.add_argument("--ingest", action="store_true", help="缺失/过期时由日 CSV 重建 parquet")
    ap.add_argument("--matrix", action="store_true", help="额外输出 N×N 交叉矩阵")
    ap.add_argument("--extra", nargs="*", default=None,
                    help="额外参与矩阵的数据 parquet（如合成产物），列名须同模板")
    ap.add_argument("--out", default=None, help="把 Markdown 结果写到该文件")
    a = ap.parse_args(argv)

    tpl = get_template("wind_gen_bt")
    if a.cases:
        root = Path(a.scan)
        pairs = [(c, root / c) for c in a.cases]
    else:
        pairs = discover(Path(a.scan))
    if not pairs:
        print(f"未发现 GEN-BT 案例目录：{a.scan}")
        return 2

    L: list[str] = []
    L.append("| 案例 | 天数 | 长运行段 | power_diff_std | bt_diff_std | bt_run_p50 | 判定 |")
    L.append("|---|---|---|---|---|---|---|")
    cals: dict[str, object] = {}
    for case_no, case_dir in pairs:
        if not ensure_parquet(case_no, case_dir, a.ingest):
            L.append(f"| {case_no} | - | - | - | - | - | 缺 parquet（加 --ingest） |")
            continue
        cal = calibrate(parquet_of(case_no))
        cals[case_no] = cal
        rep = adequacy.check(cal)
        mark = "**PASS**" if rep.ok else "**REJECT** " + "；".join(rep.problems)
        L.append(f"| {case_no} | {rep.days:.0f} | {rep.n_long_seg} | "
                 f"{rep.power_diff_std:.1f} | {rep.bt_diff_std:.4f} | "
                 f"{cal.bt_run_p50:.2f} | {mark} |")

    if a.matrix and len(cals) >= 2:
        data = {c: parquet_of(c) for c in cals}
        for p in a.extra or []:
            p = Path(p)
            # 合成产物同名 wind_gen_bt_csv.parquet 会撞键 → 用所属任务目录名区分
            label = p.parents[1].name if p.parents[1].name.startswith("SYN-") else p.stem
            data[label] = p
        refs = list(cals)
        L.append("")
        L.append("结构锚点交叉矩阵（行 = 被判数据，列 = 参考口径；"
                 "PASS/REJECT 口径同 `pipeline.structure_verdict`）")
        L.append("")
        L.append("| 被判数据 | " + " | ".join(f"参考 {r[-3:]}" for r in refs) + " |")
        L.append("|---" * (len(refs) + 1) + "|")
        for name, p in data.items():
            st = states_of(p, tpl)
            X = load_X(p, tpl)
            cells = []
            for r in refs:
                ok, tv, bad = structure_verdict(cals[r], st, tpl)
                al = dist_alignment(cals[r], X, tpl)
                cell = (f"{'PASS' if ok else 'REJECT'}<br>tv={tv:.3f}"
                        f" bt_err={al['bt_run_p50_relerr']:.3f}")
                if bad:
                    cell += " " + " / ".join(bad)
                cells.append(cell)
            L.append(f"| {name} | " + " | ".join(cells) + " |")

    text = "\n".join(L)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"\n[落盘] {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
