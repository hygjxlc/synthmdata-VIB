"""gen_bt_sim.guards — 七类守卫的取值解析层。

取值优先级：**task 显式 > 源数据推导 > 保守默认**。任何一项缺失都不中止生成，
只把来源记进 `audit/<task_id>.guards.json`，让下游知道哪些值是拍脑袋定的。

七类守卫（与 docs/design/合成工具上机清单_表头契约标定与守卫.md 对齐）：

1. 时间常数搜索范围     tau_grid         只能 task 或默认（物理先验，样本给不出边界）
2. 状态段长上下限       min_seg          源：各态段长按时间覆盖 90% 的分位；
                                       低于现役下限（H120/L10/-10min）时取现役值——
                                       短于热惯性的段里温度到不了目标态，会击穿耦合规则
3. 物理上下限与功率拐点 power_knee/cap   源：bp_p99×0.9 / bp_max×1.002；temp_range 源 min/max
4. 噪声下限             off_noise        源：停机段分段 std 中位；sb_temp_jitter 源：低值态 BT 分段 std
5. 故障幅度档位         fault_gain_frac  只能 task 或默认（健康样本里没有故障）
6. 检出阈值             freeze_hold_min  只能 task 或默认（来自契约 checks）
7. 结构闸容差           run_share_min    源：运行占比×0.85；tv_max 默认（是容差不是统计量）

可推导项要"留裕度"：样本统计量是观测值，守卫是给以后新数据设的边界，
所以拐点乘 0.9 / 上限乘 1.002 / 运行占比乘 0.85，而不是直接取样本 max。

`strict=False` 时精度类硬门（结构锚点、故障可见性）失败降级为警告而不中止，
正确性门（数值健全、物理规则）始终拦截。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# 与 calibrate / signals / pipeline 的现役常量同源；改这里等于改默认行为
DEFAULT_TAU_GRID = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0,
                    15.0, 18.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0)
DEFAULT_MIN_SEG = {"H": 120, "L": 10, "-": 10}
DEFAULT_SEG_CLIP = {"H": (30.0, 4320.0), "L": (1.0, 720.0), "-": (1.0, 2880.0)}
DEFAULT_KNEE = 1650.0
DEFAULT_CAP = 1849.5
DEFAULT_TEMP_RANGE = {"BT": (-40.0, 150.0), "BS": (-40.0, 150.0), "BU": (-40.0, 150.0)}
DEFAULT_OFF_NOISE = 0.05
DEFAULT_SB_JITTER = 0.3
DEFAULT_A1_FRAC = 0.5
DEFAULT_GAIN_FRAC = 0.5
DEFAULT_FREEZE_MIN = 60.0
DEFAULT_TV_MAX = 0.15
DEFAULT_RUN_SHARE = 0.45

# 推导项的夹逼区间：统计量越出物理常识时裁回，避免脏源把守卫带偏
MIN_SEG_BOUND = {"H": (5.0, 720.0), "L": (3.0, 360.0), "-": (3.0, 360.0)}
# 段长下限不允许低于现役值：004 实测 L/- 的时间覆盖分位只有 2min（大量抖动段），
# 照搬到标定池会让停机/待机段短于热惯性 τ，温度到不了目标态 → 耦合规则失真
MIN_SEG_FLOOR = dict(DEFAULT_MIN_SEG)
OFF_NOISE_BOUND = (0.02, 0.8)
SB_JITTER_BOUND = (0.03, 1.5)
RUN_SHARE_MARGIN = 0.85       # 运行占比下限留 15% 裕度（状态机采样波动远小于此）
TEMP_PAD = 2.0                # 温度域在样本 min/max 外扩 2℃



@dataclass
class Guard:
    """单个守卫值 + 来源痕迹。"""

    value: Any
    source: str          # task | derived | default（可带 +clamp 后缀）
    rule: str            # 取值说明（写进 guards.json）

    def to_row(self) -> dict:
        return {"value": self.value, "source": self.source, "rule": self.rule}


@dataclass
class Guards:
    """已解析的守卫集合（全部字段都有值，缺省即默认）。"""

    tau_grid: tuple[float, ...]
    min_seg: dict[str, int]
    seg_clip: dict[str, tuple[float, float]]
    power_knee: float
    power_cap: float
    temp_range: dict[str, tuple[float, float]]
    off_noise: float
    sb_temp_jitter: float
    a1_noise_frac: float
    fault_gain_frac: float
    freeze_hold_min: float
    tv_max: float
    run_share_min: float
    strict: bool
    report: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return self.report


def _attr(spec, name):
    return getattr(spec, name, None) if spec is not None else None


def _simple(spec, name, default, rule_default) -> Guard:
    v = _attr(spec, name)
    if v is not None:
        return Guard(v, "task", f"task.guards.{name}")
    return Guard(default, "default", rule_default)


# ------------------------------------------------------------ 源数据统计（标定前）

def _runs_of(st) -> list[tuple[int, int, int, int]]:
    """连续同态段 (state, i0, i1, 长度)。"""
    out: list[tuple[int, int, int, int]] = []
    n = int(st.size)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and st[j + 1] == st[i]:
            j += 1
        out.append((int(st[i]), i, j, j - i + 1))
        i = j + 1
    return out


def _time_cover(lens: list[int], frac: float = 0.90) -> float | None:
    """按时间加权的分位：长度 ≥ 返回值 的段覆盖该态总时长的 frac。

    用时间而非段数取分位，才不会被大量 1–2 帧抖动段把分位拉到 1。
    """
    if not lens:
        return None
    a = sorted(float(v) for v in lens)
    tot = sum(a)
    if tot <= 0:
        return None
    cum = 0.0
    for v in reversed(a):
        cum += v
        if cum / tot >= frac:
            return v
    return a[0]


def profile(source) -> dict:
    """标定前从源 parquet 取推导所需的统计量（与 calibrate 同一分段口径）。

    只读原始列与状态分段，不依赖标定结果，故可先于 calibrate 调用；
    全空/缺列时返空 dict，各守卫自然回落默认。
    """
    import numpy as np
    from scada_sim.calibrate import OFF, RUN, STANDBY, _states_of

    from .calibrate import _fill, _load

    raw = _load(source)
    bp_all = np.asarray(raw.get("BP"), dtype=np.float64)
    ok = np.isfinite(bp_all)
    if not ok.any():
        return {}
    bp = bp_all[ok]
    st = _states_of(bp)
    runs = _runs_of(st)
    codes = {"H": RUN, "L": STANDBY, "-": OFF}
    lens = {nm: [L for s, _, _, L in runs if s == c] for nm, c in codes.items()}

    def seg_std(v, code: int, min_len: int) -> float | None:
        """该态分段去均值后的 std 中位（分段统计，避开跨段水平差）。"""
        vals = [float(np.std(v[i0:i1 + 1] - np.mean(v[i0:i1 + 1])))
                for s, i0, i1, L in runs if s == code and L >= min_len]
        return float(np.median(vals)) if vals else None

    bt = None
    if raw.get("BT") is not None:
        bt = _fill(np.asarray(raw["BT"][ok], dtype=np.float64))

    temp: dict[str, list[float]] = {}
    for col in ("BT", "BS", "BU"):
        if raw.get(col) is None:
            continue
        v = np.asarray(raw[col][ok], dtype=np.float64)
        f = v[np.isfinite(v)]
        if f.size:
            temp[col] = [round(float(max(np.percentile(f, 0.1) - TEMP_PAD, -40.0)), 1),
                         round(float(min(np.percentile(f, 99.9) + TEMP_PAD, 150.0)), 1)]

    off = seg_std(bp, OFF, 30)
    if off is None:
        off = seg_std(bp, OFF, 5)
    sb = seg_std(bt, STANDBY, 10) if bt is not None else None
    if sb is None and bt is not None:
        sb = seg_std(bt, STANDBY, 3)

    run = st == RUN
    return {
        "rows": int(bp.size),
        "run_share": float(np.mean(run)),
        "lens_l90": {nm: _time_cover(v) for nm, v in lens.items()},
        "off_seg_std": off,
        "sb_bt_seg_std": sb,
        "temp": temp,
        "bp_max": float(np.max(bp)),
        "bp_p99": float(np.percentile(bp[run], 99)) if run.any() else 0.0,
    }



def _tau_grid(spec) -> Guard:
    tmin, tmax = _attr(spec, "tau_min"), _attr(spec, "tau_max")
    if tmin is not None and tmax is not None and float(tmax) > float(tmin):
        n = max(int(_attr(spec, "tau_steps") or 12), 4)
        lo, hi = float(tmin), float(tmax)
        step = (hi - lo) / (n - 1)
        vals = tuple(round(lo + step * i, 2) for i in range(n))
        return Guard(vals, "task",
                     f"task.guards.tau_min/tau_max={lo:g}–{hi:g} 等分 {n} 档")
    return Guard(DEFAULT_TAU_GRID, "default",
                 "现役 τ 网格 2–60min 共 16 档（未给 task 范围）")


def _min_seg(spec, prof: dict) -> dict[str, Guard]:
    raw = _attr(spec, "min_seg")
    l90 = (prof or {}).get("lens_l90") or {}
    out: dict[str, Guard] = {}
    for nm, dv in DEFAULT_MIN_SEG.items():
        v = raw.get(nm) if isinstance(raw, dict) and raw.get(nm) is not None else None
        if v is not None:
            out[nm] = Guard(int(v), "task", f"task.guards.min_seg.{nm}")
            continue
        q = l90.get(nm)
        if q is None:
            out[nm] = Guard(int(dv), "default", "现役段长下限（无源统计）")
            continue
        lo, hi = MIN_SEG_BOUND[nm]
        floor = float(MIN_SEG_FLOOR[nm])
        if float(q) < floor:
            out[nm] = Guard(int(floor), "derived+floor",
                            f"源 {nm} 态段长按时间覆盖 90% 的分位 {float(q):.0f}min "
                            f"低于现役下限 {floor:.0f}min（短段温度到不了目标态），"
                            f"取下限 {floor:.0f}min")
            continue
        got = int(round(min(max(float(q), lo), hi)))
        clamped = abs(got - float(q)) > 0.5
        out[nm] = Guard(got, "derived+clamp" if clamped else "derived",
                        f"源 {nm} 态段长按时间覆盖 90% 的分位 {float(q):.0f}min"
                        + (f"，夹逼到 [{lo:.0f}, {hi:.0f}]" if clamped else ""))
    return out


def _seg_clip(spec) -> dict[str, Guard]:
    raw = _attr(spec, "seg_clip")
    out: dict[str, Guard] = {}
    for nm, dv in DEFAULT_SEG_CLIP.items():
        v = raw.get(nm) if isinstance(raw, dict) and raw.get(nm) is not None else None
        if v is not None and len(v) == 2:
            out[nm] = Guard((float(v[0]), float(v[1])), "task",
                            f"task.guards.seg_clip.{nm}")
        else:
            out[nm] = Guard((float(dv[0]), float(dv[1])), "default",
                            "现役段长夹逼（标定前不可知）")
    return out


def _power(spec, ref: dict, prof: dict | None = None) -> tuple[Guard, Guard]:
    """第 3 类：功率拐点与上限。有源分位数就推导，否则用现役值。"""
    p = prof or {}
    bp_max = ref.get("bp_max") or p.get("bp_max")
    bp_p99 = ref.get("bp_p99") or p.get("bp_p99")
    mu = float(ref.get("run_mu") or 0.0)

    v = _attr(spec, "power_cap")
    if v is not None:
        cap = Guard(float(v), "task", "task.guards.power_cap")
    elif bp_max and float(bp_max) > 0:
        cap = Guard(round(float(bp_max) * 1.002, 1), "derived",
                    f"源 bp_max {float(bp_max):.1f} × 1.002")
    else:
        cap = Guard(DEFAULT_CAP, "default", "无源分位，用现役上限 1849.5")

    v = _attr(spec, "power_knee")
    if v is not None:
        knee = Guard(float(v), "task", "task.guards.power_knee")
    elif bp_p99 and float(bp_p99) > 0:
        knee = Guard(round(float(bp_p99) * 0.9, 1), "derived",
                     f"源 bp_p99 {float(bp_p99):.1f} × 0.9")
    else:
        knee = Guard(DEFAULT_KNEE, "default", "无源分位，用现役拐点 1650")

    # 夹逼：必须高于运行均值、低于上限，否则软饱和会压扁全部运行段
    lo = mu * 1.1 if mu > 0 else 0.0
    hi = float(cap.value) * 0.995
    kv = float(knee.value)
    kv2 = min(max(kv, lo), hi)
    if abs(kv2 - kv) > 1e-9:
        knee = Guard(round(kv2, 1), knee.source + "+clamp",
                     f"{knee.rule}，夹逼到 [{lo:.1f}, {hi:.1f}]")
    return knee, cap


def _temp_range(spec, prof: dict | None = None) -> Guard:
    raw = _attr(spec, "temp_range")
    if isinstance(raw, dict) and raw.get("lo") is not None and raw.get("hi") is not None:
        rng = {k: (float(raw["lo"]), float(raw["hi"])) for k in DEFAULT_TEMP_RANGE}
        return Guard(rng, "task", "task.guards.temp_range（仅记录，剪切仍由 FDL ranges 执行）")
    temp = (prof or {}).get("temp") or {}
    if temp:
        rng = {k: (float(v[0]), float(v[1])) for k, v in temp.items()}
        for k, dv in DEFAULT_TEMP_RANGE.items():
            rng.setdefault(k, dv)
        return Guard(rng, "derived",
                     f"源各温度通道 0.1/99.9 分位外扩 {TEMP_PAD:g}℃（仅记录）")
    return Guard(DEFAULT_TEMP_RANGE, "default",
                 "现役温度域 ±40–150℃（仅记录）")


def _bounded(spec, name: str, prof: dict, key: str, bound: tuple[float, float],
             default: float, rule_default: str, label: str) -> Guard:
    """task > 源分段统计（夹逼到 bound）> 默认。"""
    v = _attr(spec, name)
    if v is not None:
        return Guard(float(v), "task", f"task.guards.{name}")
    q = (prof or {}).get(key)
    if q is None:
        return Guard(default, "default", rule_default)
    lo, hi = bound
    x = round(min(max(float(q), lo), hi), 3)
    clamped = abs(x - float(q)) > 1e-3
    return Guard(x, "derived+clamp" if clamped else "derived",
                 f"源{label} {float(q):.3f}"
                 + (f"，夹逼到 [{lo:g}, {hi:g}]" if clamped else ""))


def _run_share(spec, prof: dict) -> Guard:
    v = _attr(spec, "run_share_min")
    if v is not None:
        return Guard(float(v), "task", "task.guards.run_share_min")
    rs = (prof or {}).get("run_share")
    if rs is None:
        return Guard(DEFAULT_RUN_SHARE, "default", "现役运行占比下限 0.45")
    x = round(min(max(float(rs) * RUN_SHARE_MARGIN, 0.2), 0.95), 3)
    clamped = abs(x - float(rs) * RUN_SHARE_MARGIN) > 1e-3
    return Guard(x, "derived+clamp" if clamped else "derived",
                 f"源运行占比 {float(rs):.3f} × {RUN_SHARE_MARGIN}"
                 + ("，夹逼到 [0.2, 0.95]" if clamped else ""))



def resolve(task, cal=None, prof: dict | None = None) -> Guards:
    """解析七类守卫。

    prof = `profile(src)` 的产物，用于标定前推导第 2/3/4/7 类；缺省则这些项
    回落默认。cal 用于补 run_mu（功率拐点夹逼）与标定后的参考分位。
    """
    spec = getattr(task, "guards", None)
    ref = (getattr(cal, "reference", None) or {}) if cal is not None else {}
    prof = prof or {}

    tau = _tau_grid(spec)
    ms = _min_seg(spec, prof)
    sc = _seg_clip(spec)
    knee, cap = _power(spec, ref, prof)
    temp = _temp_range(spec, prof)
    off_noise = _bounded(spec, "off_noise", prof, "off_seg_std", OFF_NOISE_BOUND,
                         DEFAULT_OFF_NOISE, "现役停机噪声 0.05（防恒定段误报）",
                         "停机段分段 std 中位")
    sb_jitter = _bounded(spec, "sb_temp_jitter", prof, "sb_bt_seg_std",
                         SB_JITTER_BOUND, DEFAULT_SB_JITTER,
                         "现役低值态目标温度抖动 0.3℃", "低值态 BT 分段 std 中位")
    a1_frac = _simple(spec, "a1_noise_frac", DEFAULT_A1_FRAC,
                      "现役风速噪声占比 0.5×std")
    gain = _simple(spec, "fault_gain_frac", DEFAULT_GAIN_FRAC,
                   "现役故障可见性折算 0.5")
    freeze = _simple(spec, "freeze_hold_min", DEFAULT_FREEZE_MIN,
                     "现役冻结检出阈 60min")
    tv = _simple(spec, "tv_max", DEFAULT_TV_MAX, "现役模式 TV 上限 0.15")
    share = _run_share(spec, prof)
    strict = bool(_attr(spec, "strict") or False)

    rows = [tau, knee, cap, temp, off_noise, sb_jitter, a1_frac,
            gain, freeze, tv, share, *ms.values(), *sc.values()]
    srcs = [r.source.split("+")[0] for r in rows]
    report = {
        "1_tau_grid": tau.to_row(),
        "2_segment": {f"min_seg.{k}": v.to_row() for k, v in ms.items()}
                     | {f"seg_clip.{k}": v.to_row() for k, v in sc.items()},
        "3_physical": {"power_knee": knee.to_row(), "power_cap": cap.to_row(),
                       "temp_range": temp.to_row()},
        "4_noise": {"off_noise": off_noise.to_row(),
                    "sb_temp_jitter": sb_jitter.to_row(),
                    "a1_noise_frac": a1_frac.to_row()},
        "5_fault_gain": gain.to_row(),
        "6_detect": {"freeze_hold_min": freeze.to_row()},
        "7_structure": {"tv_max": tv.to_row(), "run_share_min": share.to_row()},
        "strict": strict,
        "summary": {"task": srcs.count("task"),
                    "derived": srcs.count("derived"),
                    "default": srcs.count("default"),
                    "total": len(srcs)},
    }
    if prof:
        report["0_profile"] = prof
    return Guards(
        tau_grid=tuple(tau.value),
        min_seg={k: int(v.value) for k, v in ms.items()},
        seg_clip={k: tuple(v.value) for k, v in sc.items()},
        power_knee=float(knee.value),
        power_cap=float(cap.value),
        temp_range=dict(temp.value),
        off_noise=float(off_noise.value),
        sb_temp_jitter=float(sb_jitter.value),
        a1_noise_frac=float(a1_frac.value),
        fault_gain_frac=float(gain.value),
        freeze_hold_min=float(freeze.value),
        tv_max=float(tv.value),
        run_share_min=float(share.value),
        strict=strict,
        report=report,
    )


def dump(path, g: Guards) -> None:
    """把守卫快照写到 audit/<task_id>.guards.json。"""
    import json
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(g.as_dict(), ensure_ascii=False, indent=2,
                            default=str), encoding="utf-8")
