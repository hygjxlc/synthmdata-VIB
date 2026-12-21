"""scada_sim.evals — 可视化评估包（线 C1）：3 图 + 统计卡（设计 §7.1 audit/evals×4）。

产物（<task_dir>/audit/evals/，设计 §7.1）：
- eval_timeseries.png   — 时序对照：真实相位段 / 合成矩阵，CF/CG × 各台（首 RUN 起 7 天窗口）；
- eval_state_ribbon.png — 状态带对照：真实（CF 三态反推）/ 合成（状态机真值）上下双带；
- eval_distribution.png — 分布对照：CF/CG × RUN/LOW 四象限密度直方 + 真实侧 p5/p50/p95；
- stats_card.md         — 统计卡：判定汇总（阈值 + sensor 豁免）+ 逐台明细（实测值 + 相对误差）。

口径约束（防漂移）：
- 判定表直接调用 archive.dist_alignment（与 run.json quality.dist_alignment 同一函数）；
- 单台统计经 archive._unit_stats（dist_alignment 同源）；真实侧读 calib.source 相位段。

字体/降级：图内文字全 ASCII（不依赖中文字体）；参考缺失 → 图退化单侧；
渲染异常由调用方（pipeline._render_evals）兜底降级，不阻断归档。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import matplotlib
matplotlib.use("Agg")                            # 无显示环境（服务器/CI）可渲染
from matplotlib import pyplot as plt             # noqa: E402
from matplotlib.colors import ListedColormap     # noqa: E402
from matplotlib.patches import Patch             # noqa: E402

from . import archive as arch                    # noqa: E402
from .calibrate import (CalibParams, OFF, RUN,   # noqa: E402
                        STANDBY, _columns, _states_of)
from .task import TaskConfig                     # noqa: E402

_SPD = 1440                                      # 样本/天（分钟采样）
_WIN = 7 * _SPD                                  # 时序对照窗口（7 天）
_COLORS = {RUN: "#2ca02c", STANDBY: "#f0c419", OFF: "#c8c8c8"}
_CMAP = ListedColormap([_COLORS[RUN], _COLORS[STANDBY], _COLORS[OFF]])
_NAMES = {RUN: "RUN", STANDBY: "STANDBY", OFF: "OFF"}

# 判据阈值（设计 §10，与 test_pipeline_e2e 判据 2/3 对齐）
_TV_MAX = 0.15
_RUN_MEAN_MAX = 0.02
_DIFF_STD_MAX = 0.30
_VANE_P50_MAX = 0.05
_LOW_P50_MAX = 0.20

_EXEMPT = "豁免（sensor 注入语义；判据 5 验收）"


# ---------------------------------------------------------------- 数据侧

def _ref_units(calib: CalibParams) -> list[str]:
    """标定单位序（X 列序约定，与 dist_alignment 一致）。"""
    return list(calib.units)


def _read_reference(calib: CalibParams) -> np.ndarray | None:
    """calib.source 相位段 → n×6 矩阵（units × [current, guide_vane] 交错列序）。

    scale_mode=phase_a 取全段起点，phase_b 取 phase_b_start；缺文件/缺列 → None。
    """
    src = Path(calib.source)
    if not src.exists():
        return None
    try:
        t = pq.read_table(src)
    except Exception:
        return None
    names = list(t.column_names)
    cf_idx, cg_idx = _columns(names)
    s0 = 0 if calib.scale_mode == "phase_a" else int(calib.phase_b_start)
    cols = []
    for u in _ref_units(calib):
        if u not in cf_idx or u not in cg_idx:
            return None
        cols.append(np.asarray(t.column(cf_idx[u]).to_numpy(zero_copy_only=False),
                               dtype=np.float64)[s0:])
        cols.append(np.asarray(t.column(cg_idx[u]).to_numpy(zero_copy_only=False),
                               dtype=np.float64)[s0:])
    n = min((c.size for c in cols), default=0)
    return np.column_stack([c[:n] for c in cols]) if n else None


def _align_window(cf: np.ndarray, thr: float, win: int = _WIN) -> tuple[int, int]:
    """首个 RUN 帧起 `win` 样本窗口（不足截断；无 RUN 从 0 起）。"""
    run = cf > thr
    s0 = int(np.argmax(run)) if run.any() else 0
    return s0, min(s0 + win, cf.size)


def _slice(mat: np.ndarray, win: tuple[int, int] | None) -> np.ndarray:
    return mat if win is None else mat[win[0]:win[1]]


def _synth_states(states_synth, X: np.ndarray, win: tuple[int, int] | None,
                  units: list[str]) -> np.ndarray:
    """合成侧状态矩阵 len(units)×n（优先状态机真值；缺失/长度不足回退 CF 三态反推）。"""
    s0, s1 = win if win else (0, X.shape[0])
    rows = []
    for i, u in enumerate(units):
        arr = states_synth.get(u) if isinstance(states_synth, dict) else None
        arr = np.asarray(arr) if arr is not None else None
        if arr is not None and arr.size >= s1:
            rows.append(arr[s0:s1].astype(np.int8))
        else:
            rows.append(_states_of(X[s0:s1, 2 * i]))
    n = min(r.size for r in rows)
    return np.vstack([r[:n] for r in rows])


# ---------------------------------------------------------------- 图 1：时序

def _plot_timeseries(calib, real, real_win, X, synth_win, out: Path) -> Path:
    """2×(CF/CG) × 各台：真实（灰）vs 合成（蓝）线叠图。"""
    units = _ref_units(calib)
    fig, axes = plt.subplots(2, len(units), figsize=(5.0 * len(units), 6.4),
                             squeeze=False, sharex="row")
    rs = _slice(real, real_win) if real is not None else None
    ss = _slice(X, synth_win)
    for ui in range(len(units)):
        for ri, tag in enumerate(("CF001 current", "CG001 guide_vane")):
            ax = axes[ri, ui]
            ci = 2 * ui + ri
            if rs is not None:
                ax.plot(np.arange(rs.shape[0]) / _SPD, rs[:, ci],
                        color="#9a9a9a", lw=0.7, label="real")
            ax.plot(np.arange(ss.shape[0]) / _SPD, ss[:, ci],
                    color="#1f77b4", lw=0.7, alpha=0.85, label="synth")
            if ui == 0:
                ax.set_ylabel(tag.split(" ")[0], fontsize=9)
            if ri == 0:
                ax.set_title(f"HTG{units[ui]} {tag}", fontsize=10)
            ax.tick_params(labelsize=8)
            if ui == 0 and ri == 0:
                ax.legend(fontsize=8, loc="upper right")
    for ax in axes[1, :]:
        ax.set_xlabel("days (aligned window)")
    fig.suptitle("timeseries: real vs synth (7-day window from first RUN)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = out / "eval_timeseries.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 图 2：状态带

def _plot_ribbon(calib, real, real_win, states_synth, X, synth_win, out: Path) -> Path:
    """状态带对照：上=真实（CF 三态反推），下=合成（状态机真值）。"""
    units = _ref_units(calib)
    panels = []
    if real is not None:
        rs = _slice(real, real_win)
        panels.append(("real", np.vstack([_states_of(rs[:, 2 * i])
                                          for i in range(len(units))])))
    panels.append(("synth", _synth_states(states_synth, X, synth_win, units)))
    fig, axes = plt.subplots(len(panels), 1, figsize=(15, 1.9 * len(panels)),
                             squeeze=False)
    for ax, (name, codes) in zip(axes[:, 0], panels):
        ax.imshow(codes, aspect="auto", cmap=_CMAP, vmin=-0.5, vmax=2.5,
                  interpolation="nearest",
                  extent=(0, codes.shape[1] / _SPD, len(units), 0))
        ax.set_yticks(np.arange(len(units)) + 0.5)
        ax.set_yticklabels([f"{name} {u}" for u in units], fontsize=8)
        ax.tick_params(labelsize=8)
    axes[-1, 0].set_xlabel("days (aligned window)")
    handles = [Patch(facecolor=_COLORS[k], label=_NAMES[k])
               for k in (RUN, STANDBY, OFF)]
    axes[0, 0].legend(handles=handles, fontsize=8, ncol=3, loc="upper right",
                      framealpha=0.9)
    fig.suptitle("state ribbon: real vs synth", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = out / "eval_state_ribbon.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 图 3：分布

def _pools(mat: np.ndarray, thr: float, units: list[str]) -> dict[str, np.ndarray]:
    """矩阵 → {cf_run, cf_low, cg_run, cg_low} 池（全部机组合并）。"""
    acc: dict[str, list[np.ndarray]] = {k: [] for k in
                                        ("cf_run", "cf_low", "cg_run", "cg_low")}
    for i in range(len(units)):
        cf, cg = mat[:, 2 * i], mat[:, 2 * i + 1]
        run = cf > thr
        acc["cf_run"].append(cf[run])
        acc["cf_low"].append(cf[~run])
        acc["cg_run"].append(cg[run])
        acc["cg_low"].append(cg[~run])
    out = {}
    for k, arrs in acc.items():
        arrs = [a for a in arrs if a.size]
        out[k] = np.concatenate(arrs) if arrs else np.zeros(0)
    return out


def _plot_distribution(calib, real, real_win, X, synth_win, out: Path) -> Path:
    """CF/CG × RUN/LOW 四象限：密度直方（real vs synth，两面板同柱宽）。"""
    units = _ref_units(calib)
    thr = calib.run_threshold
    rp = _pools(_slice(real, real_win), thr, units) if real is not None else None
    sp = _pools(_slice(X, synth_win), thr, units)
    facets = (("cf_run", "CF001 | RUN"), ("cf_low", "CF001 | LOW"),
              ("cg_run", "CG001 | RUN"), ("cg_low", "CG001 | LOW"))
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.2), squeeze=False)
    for (key, title), ax in zip(facets, axes.ravel()):
        rv = rp[key] if rp is not None else np.zeros(0)
        sv = sp[key]
        base = rv if rv.size else sv
        if base.size:
            edges = np.histogram_bin_edges(base, bins=60)
            if rv.size:
                ax.hist(rv, bins=edges, density=True, alpha=0.45,
                        color="#9a9a9a", label="real")
            if sv.size:
                ax.hist(sv, bins=edges, density=True, alpha=0.45,
                        color="#1f77b4", label="synth")
            for q, ls in ((5, ":"), (50, "--"), (95, ":")):
                ax.axvline(float(np.percentile(base, q)), color="#444444",
                           lw=0.8, ls=ls, alpha=0.7)
        ax.set_title(title + ("  (p5/p50/p95 on real)" if rv.size else ""),
                     fontsize=10)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8)
    fig.suptitle("distribution: real vs synth", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = out / "eval_distribution.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 统计卡

def _pct(v) -> str:
    return f"{float(v) * 100:.2f}%"


def _judge(v: float, thr: float, exempt: bool) -> str:
    if v <= thr:
        return "通过"
    return _EXEMPT if exempt else "超差"


def _fault_desc(task: TaskConfig) -> str:
    f = task.fault
    if f.type == "none":
        return "无（clean 样本）"
    sub = f"/{f.sensor_subtype}" if f.sensor_subtype else ""
    return f"{f.type}{sub} @{f.target_unit} {f.signal}（severity={f.severity}）"


def _stats_card(task: TaskConfig, calib: CalibParams, X_synth: np.ndarray,
                alignment: dict, synth_csv: str | Path | None, out: Path) -> Path:
    """统计卡（Markdown）：判定汇总 + 逐台明细；sensor 类统计项超阈标豁免。

    豁免边界（设计 §9.2 精神）：sensor 注入是"传感器故障语义"，必然改变统计口径，
    统计验收走判据 5（检出匹配）；结构锚点（TV / 段长）不受注入影响，不豁免。
    """
    units = _ref_units(calib)
    band = (calib.reference_stats or {}).get("run_len_p") or {}
    exempt = task.fault.type == "sensor"
    a = alignment

    tv = float(a.get("mode_tv", 0.0))
    summary = [
        ("结构锚点", "联合模式 TV", f"{tv:.3f}", "≤ 0.15", _judge(tv, _TV_MAX, False)),
        ("统计对齐", "run_mean 最大相对误差", _pct(a.get("run_mean_relerr_max", 0.0)),
         "≤ 2%", _judge(float(a.get("run_mean_relerr_max", 0.0)),
                        _RUN_MEAN_MAX, exempt)),
        ("统计对齐", "diff_std 最大相对误差", _pct(a.get("diff_std_relerr_max", 0.0)),
         "≤ 30%", _judge(float(a.get("diff_std_relerr_max", 0.0)),
                         _DIFF_STD_MAX, exempt)),
        ("统计对齐", "vane_p50 最大相对误差", _pct(a.get("vane_p50_relerr_max", 0.0)),
         "≤ 5%", _judge(float(a.get("vane_p50_relerr_max", 0.0)),
                        _VANE_P50_MAX, exempt)),
        ("统计对齐", "low_p50 最大相对误差", _pct(a.get("low_p50_relerr_max", 0.0)),
         "≤ 20%", _judge(float(a.get("low_p50_relerr_max", 0.0)),
                         _LOW_P50_MAX, exempt)),
    ]
    bad_units = []
    for u in units:
        p50 = (a.get("run_len_p50") or {}).get(u)
        b = band.get(u)
        if p50 is None or not b:
            continue
        if not (b[0] <= float(p50) <= b[-1]):
            bad_units.append(u)
    summary.append(("结构锚点", "run_len_p50 越界台数", f"{len(bad_units)} 台",
                    "0 台", "超差" if bad_units else "通过"))

    lines = [
        f"# 统计卡 — {task.task_id}",
        "",
        f"- 故障: {_fault_desc(task)}",
        f"- 标定源: {calib.source}（scale_mode={calib.scale_mode}）",
        "- 判定口径: 与 run.json `quality.dist_alignment` 同源（archive.dist_alignment）",
        "- 判定列: 实测 ≤ 阈值 → 通过；sensor 类样本统计项超阈 → 豁免（判据 5 验收）",
        "",
        "## 判定汇总",
        "",
        "| 判据 | 指标 | 实测 | 阈值 | 判定 |",
        "|------|------|------|------|------|",
    ]
    lines += [f"| {s} | {n} | {v} | {t} | {j} |" for s, n, v, t, j in summary]

    rel = {k: (a.get(k) or {}) for k in
           ("run_mean_relerr", "diff_std_relerr", "vane_p50_relerr", "low_p50_relerr")}
    lines += [
        "",
        "## 逐台明细（实测值 + 相对误差）",
        "",
        "| 机组 | run_mean | diff_std | vane_p50 | low_p50 | run_len_p50 | 段长带 |",
        "|------|----------|----------|----------|---------|-------------|--------|",
    ]
    for i, u in enumerate(units):
        mu_s, ds_s, vp_s, lp_s = arch._unit_stats(calib, X_synth[:, 2 * i],
                                                  X_synth[:, 2 * i + 1])
        p50 = (a.get("run_len_p50") or {}).get(u)
        b = band.get(u)
        if p50 is None or not b:
            in_band = "—"
        else:
            in_band = "在带内" if b[0] <= float(p50) <= b[-1] else "越界"
        lines.append(
            f"| {u} | {mu_s:,.1f} ({_pct(rel['run_mean_relerr'].get(u, 0.0))}) "
            f"| {ds_s:.2f} ({_pct(rel['diff_std_relerr'].get(u, 0.0))}) "
            f"| {vp_s:.2f} ({_pct(rel['vane_p50_relerr'].get(u, 0.0))}) "
            f"| {lp_s:.3f} ({_pct(rel['low_p50_relerr'].get(u, 0.0))}) "
            f"| {'' if p50 is None else int(p50)} | {in_band} |")
    if synth_csv:
        lines += ["", f"> 合成 CSV: `{Path(synth_csv).name}`；图内文字为 ASCII 以规避字体依赖。"]
    lines.append("")
    p = out / "stats_card.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


# ---------------------------------------------------------------- 入口

def render_evals(calib: CalibParams, X_synth: np.ndarray, states_synth,
                 synth_csv: str | Path | None, task: TaskConfig,
                 out_dir: str | Path) -> dict[str, str]:
    """渲染 4 件产物（设计 §7.1）→ {名: 路径}；异常由调用方兜底降级 None。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    real = _read_reference(calib)
    real_win = _align_window(real[:, 0], calib.run_threshold) if real is not None else None
    synth_win = _align_window(X_synth[:, 0], calib.run_threshold)
    paths = {
        "eval_timeseries": _plot_timeseries(calib, real, real_win, X_synth, synth_win, out),
        "eval_state_ribbon": _plot_ribbon(calib, real, real_win, states_synth,
                                          X_synth, synth_win, out),
        "eval_distribution": _plot_distribution(calib, real, real_win, X_synth,
                                                synth_win, out),
    }
    alignment = arch.dist_alignment(calib, X_synth)
    paths["stats_card"] = _stats_card(task, calib, X_synth, alignment,
                                      synth_csv, out)
    return {k: str(v) for k, v in paths.items()}
