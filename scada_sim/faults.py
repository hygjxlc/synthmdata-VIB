"""scada_sim.faults — 故障注入层（设计 §5.3 / 判据 5 检出语义锁定）。

三类故障（wear/surge/sensor）在干净信号层输出（signals.synthesize_clean）
上叠加，注入范围 = fault.window ∩ RUN 段**内部帧**（段首尾各 guard=3 帧不
收）：过渡带（_rise 首帧）与低值段保持干净 —— 低值域规则 4/5/8 与过渡形态
不被扰动。

与 noisecheck 检出的精确对齐（线 A 检查器实现锁定，设计 §14#4）：
- SCADA_CSV_SPIKE：robust z = 0.6745·(x−med)/MAD > 4.5 且 ratio > 0.0005
  （仅运行域 CF）。注入幅度 s = factor·σ_ref，σ_ref = 注入前运行域
  MAD/0.6745 实测 ⇒ z ≥ factor（5.5/8/16 > 4.5）；注入方向取**远离 med**
  的一侧（该侧越量程时换侧，双越界兜底 clip）⇒ 命中不被夹断。
- SCADA_CSV_FREEZE：恒定段 = np.diff==0（精确相等）且段内 CF>100。
  冻结 = 精确复制起点值（不经浮点运算）；起点取窗口内首个"连续 RUN
  内部帧 ≥ min(档位时长, 60)"且值 ∈[5000,15000] 的帧；长度 min(档位时长,
  段长) ≥60min ⇒ 必检出。
- SCADA_CSV_RANGE：任一越界点即报（WARN）。wear/surge/step/spike 经软墙
  _soft_cap 保证不越界；sensor drift 的越界是设计语义（缓变漂移穿包络），
  声明于 expected_findings（SCADA_CSV_RANGE + RANGE_DCS_FAN_*）。
- step 恒不触发 SPIKE：50/50 电平位移使 med≈中点、MAD≈Δ/2 ⇒
  z = 0.6745·(Δ/2)/(Δ/2) = 0.6745 < 4.5（与幅值无关）⇒ expected=[]，
  可辨识性交给 L3（分布直方图）。

实现偏差（探针实证驱动）：
1. drift 方向固定正向（+）：设计表 ±1/4/10% 量程/天为档位自由度；定正向使
   expected_findings 无 rng 依赖、可静态计算，且 guide_vane 通道不破坏规则 3
   （CG≥30 占运行帧 ≥95%）。**约束**：drift 窗口占比 < 50% 时漂移段与正常段
   的混合分布可能连带触发 SCADA_CSV_SPIKE（MAD 未被漂移充分撑开，z 越过
   4.5）—— 任务配置建议窗口 ≥ 全时长一半（demo 15/30 天即此口径）。
2. wear 的 CF 顶部用 _soft_cap（溢出半幅折返）替代硬 clip：u11 severe 在
   窗口末均值意义越包络 ~400（波动放大 2.5×），硬 clip 会形成 ≥60min 精确
   恒定段 → SCADA_CSV_FREEZE 误报（clean 样本须 verdict=pass）；半幅折返
   保持值域 <hi 且逐帧互异（物理对应传感器近饱和区的压缩特性）。
3. wear 的"首尾 1/4 段均值差 = 0.75×设计幅度"（线性趋势下首尾 1/4 中点
   差）；判据 5 验收侧（features.py）按 0.8×0.75 折算实现。

档位参数表见 WEAR_LEVELS / SURGE_LEVELS / DRIFT_RATE / FREEZE_MIN /
STEP_FRAC / SPIKE_LEVEL（设计 §5.3 逐字取值）。
"""
from __future__ import annotations

import numpy as np

from .state_machine import RUN, segments
from .template import get_template

_GUARD = 3                                 # 段边界保护帧数（_rise 过渡首帧）
_FREEZE_LO, _FREEZE_HI = 5000.0, 15000.0   # 冻结有效运行时域（设计 §5.3）
_FREEZE_MIN_RUN = 60                       # 冻结段最短连续时长（≥检出 60min）
_CG_LAG_FRAC = 1.0 / 36.0                  # 喘振导叶相位滞后 10° = period/36
_CG_AMP_FRAC = 0.5                         # 喘振导叶幅度 = 0.5·slope·A

WEAR_LEVELS = {                # (基线漂移 k_w, 波动放大 a_w, 导叶补偿 pp)
    "mild": (0.02, 0.30, 0.5),
    "moderate": (0.05, 0.80, 1.2),
    "severe": (0.10, 1.50, 2.5),
}
SURGE_LEVELS = {               # (A/μ0, 周期 min, burst on min, burst off min)
    "mild": (0.01, 30.0, 30.0, 120.0),
    "moderate": (0.03, 15.0, 60.0, 60.0),
    "severe": (0.08, 8.0, 120.0, 30.0),
}
DRIFT_RATE = {"mild": 0.01, "moderate": 0.04, "severe": 0.10}    # 量程比例/天
FREEZE_MIN = {"mild": 240, "moderate": 720, "severe": 2880}      # 分钟
STEP_FRAC = {"mild": 0.005, "moderate": 0.02, "severe": 0.05}    # ×通道基线
SPIKE_LEVEL = {"mild": (5.5, 0.001), "moderate": (8.0, 0.005),
               "severe": (16.0, 0.02)}                           # (factor, 次/min)


def window_slice(task, n: int) -> tuple[int, int]:
    """故障窗口 → 绝对帧区间 [w0, w1)（越界自动收口到 [0, n]）。"""
    w = task.fault.window
    if w is None:
        return 0, 0
    spd = 86400.0 / float(task.operating.sample_interval_s)
    w0 = int(round(w.start_day * spd))
    w1 = int(round((w.start_day + w.duration_days) * spd))
    w0 = max(0, min(w0, n))
    w1 = max(w0, min(w1, n))
    return w0, w1


def expected_findings(task, calib) -> list[str]:
    """预期检出项清单（run.json.expected_findings，设计 §7.3/§9.2 豁免矩阵）。

    none/wear/surge → []；freeze→[SCADA_CSV_FREEZE]；spike→[SCADA_CSV_SPIKE]；
    step→[]（数学不可检出）；drift→正向漂移终点穿包络时 RANGE 双项声明
    （noisecheck 检出 id + M6 规则 id 混排，与设计 §7.3 示例一致）。
    """
    f = task.fault
    if f.type != "sensor":
        return []
    if f.sensor_subtype == "freeze":
        return ["SCADA_CSV_FREEZE"]
    if f.sensor_subtype == "spike":
        return ["SCADA_CSV_SPIKE"]
    if f.sensor_subtype == "step":
        return []
    tpl = get_template(task.asset.template)
    uc = calib.units[f.target_unit]
    days = float(f.window.duration_days)
    if f.signal == "guide_vane":
        final = (float(uc.vane_p50)
                 + DRIFT_RATE[f.severity] * tpl.span_of("guide_vane") * days)
        if final > tpl.range_of("guide_vane")[1]:
            return ["SCADA_CSV_RANGE", "RANGE_DCS_FAN_VANE"]
        return []
    final = (float(uc.mu_run)
             + DRIFT_RATE[f.severity] * tpl.span_of("current") * days)
    if final > tpl.range_of("current")[1]:
        return ["SCADA_CSV_RANGE", "RANGE_DCS_FAN_CURRENT"]
    return []


def inject(task, calib, template, X, states_by_unit, rng
           ) -> tuple[np.ndarray, dict]:
    """干净信号 X 上叠加故障 → (X2, meta)。none 返回副本（不消耗 rng）。

    X 列序 = template.data_columns()；states_by_unit[u] = 该台状态序列。
    """
    X2 = X.copy()
    f = task.fault
    n = X.shape[0]
    w0, w1 = window_slice(task, n)
    spd = 86400.0 / float(task.operating.sample_interval_s)
    meta = {"fault": f.type, "severity": f.severity,
            "target_unit": f.target_unit, "signal": f.signal,
            "subtype": f.sensor_subtype, "window": [w0, w1],
            "n_run_frames": 0, "detail": {}}
    if f.type == "none":
        return X2, meta
    u = f.target_unit
    uc = calib.units[u]
    mask = _run_inside_mask(states_by_unit[u], w0, w1)
    meta["n_run_frames"] = int(mask.sum())
    if f.type == "wear":
        meta["detail"] = _wear(X2, X, template, u, uc, mask, w0, w1, f.severity)
    elif f.type == "surge":
        meta["detail"] = _surge(X2, X, template, u, uc, mask, w0, f.severity, rng)
    elif f.sensor_subtype == "drift":
        meta["detail"] = _drift(X2, X, template, u, mask, w0, spd,
                                f.severity, f.signal)
    elif f.sensor_subtype == "freeze":
        meta["detail"] = _freeze(X2, X, template, u, mask, f.severity, f.signal)
    elif f.sensor_subtype == "step":
        meta["detail"] = _step(X2, X, template, u, uc, mask, f.severity, f.signal)
    else:                                             # sensor.spike
        meta["detail"] = _spike(X2, X, template, u, mask, w0, w1, spd,
                                f.severity, rng)
    return X2, meta


# ---------------------------------------------------------------- 故障实现

def _wear(X2, X, template, u, uc, mask, w0, w1, sev) -> dict:
    """磨损：μ(t)=μ0(1+k·t) + 波动×(1+a·t)（CF）；CG += c（pp）。软墙护栏。"""
    k_w, a_w, c_w = WEAR_LEVELS[sev]
    ci = template.channel_index(u, "current")
    gi = template.channel_index(u, "guide_vane")
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return {"n_frames": 0}
    t = (idx - w0) / float(max(w1 - w0, 1))            # 窗口内相对时长 0→1
    mu0 = float(uc.mu_run)
    x = X[idx, ci]
    X2[idx, ci] = _soft_cap(x + k_w * mu0 * t + (x - mu0) * a_w * t,
                            *template.range_of("current"))
    X2[idx, gi] = _soft_cap(X[idx, gi] + c_w * t,
                            *template.range_of("guide_vane"))
    return {"k_w": k_w, "a_w": a_w, "c_w_pp": c_w, "n_frames": int(idx.size)}


def _surge(X2, X, template, u, uc, mask, w0, sev, rng) -> dict:
    """喘振：A·burst(t)·sin(2πt/T+φ)；CG 幅度 0.5·slope·A、相位滞后 10°。"""
    a_frac, period, on, off = SURGE_LEVELS[sev]
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return {"n_frames": 0}
    amp = a_frac * float(uc.mu_run)
    t = (idx - w0).astype(np.float64)
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    burst = (np.mod(t, on + off) < on).astype(np.float64)
    w = 2.0 * np.pi / period
    ci = template.channel_index(u, "current")
    gi = template.channel_index(u, "guide_vane")
    X2[idx, ci] = _soft_cap(X[idx, ci] + amp * burst * np.sin(w * t + phi),
                            *template.range_of("current"))
    lag = period * _CG_LAG_FRAC
    amp_cg = _CG_AMP_FRAC * float(uc.vane_slope) * amp
    X2[idx, gi] = _soft_cap(
        X[idx, gi] + amp_cg * burst * np.sin(w * (t - lag) + phi),
        *template.range_of("guide_vane"))
    return {"A": amp, "period_min": period, "on_min": on, "off_min": off,
            "n_frames": int(idx.size)}


def _drift(X2, X, template, u, mask, w0, spd, sev, chan) -> dict:
    """漂移：x += rate·量程·窗口内天数（正向；不夹逼 —— 越界是检出路径）。"""
    rate = DRIFT_RATE[sev]
    span = template.span_of(chan)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return {"n_frames": 0, "total": 0.0}
    days = (idx - w0) / spd
    off = rate * span * days
    ci = template.channel_index(u, chan)
    X2[idx, ci] = X[idx, ci] + off
    return {"rate_per_day": rate, "total": float(off[-1]),
            "n_frames": int(idx.size)}


def _freeze(X2, X, template, u, mask, sev, chan) -> dict:
    """冻结：首个"连续 RUN 内部帧 ≥ min(档位,60)"段的起点值精确 hold。"""
    dur = FREEZE_MIN[sev]
    cf = X[:, template.channel_index(u, "current")]
    idx = np.flatnonzero(mask & (cf >= _FREEZE_LO) & (cf <= _FREEZE_HI))
    if idx.size == 0:
        return {"length": 0}
    breaks = np.flatnonzero(np.diff(idx) != 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [idx.size - 1]))
    need = int(min(dur, _FREEZE_MIN_RUN))
    pick = None
    for a, b in zip(starts, ends):                     # 首个 ≥need 段；否则最长
        L = int(b - a + 1)
        if pick is None or L > pick[1] - pick[0] + 1:
            pick = (int(a), int(b))
        if L >= need:
            break
    seg = idx[pick[0]:pick[1] + 1]
    L = int(min(dur, seg.size))
    col = template.channel_index(u, chan)
    hold = float(X[seg[0], col])
    X2[seg[:L], col] = hold                            # 精确等值 → diff==0
    return {"start_abs": int(seg[0]), "length": L, "value": hold}


def _step(X2, X, template, u, uc, mask, sev, chan) -> dict:
    """跳变：窗口内首个 RUN 内部帧起 +Δ（×通道基线）持续到窗口末。"""
    frac = STEP_FRAC[sev]
    base = float(uc.mu_run) if chan == "current" else float(uc.vane_p50)
    delta = frac * base
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return {"start_abs": None, "delta": delta, "n_frames": 0}
    i0 = int(idx[0])
    sel = mask & (np.arange(mask.size) >= i0)
    col = template.channel_index(u, chan)
    X2[sel, col] = _soft_cap(X[sel, col] + delta, *template.range_of(chan))
    return {"start_abs": i0, "delta": delta, "n_frames": int(sel.sum())}


def _spike(X2, X, template, u, mask, w0, w1, spd, sev, rng) -> dict:
    """野值：σ_ref=运行域 MAD/0.6745（注入前实测）；远离 med 一侧注入。"""
    factor, rate = SPIKE_LEVEL[sev]
    ci = template.channel_index(u, "current")
    lo, hi = template.range_of("current")
    cf = X[:, ci]
    run_vals = cf[cf > float(template.run_threshold)]
    idx = np.flatnonzero(mask)
    window_min = (w1 - w0) * (1440.0 / spd)            # 每帧分钟 = 1440/spd
    k = min(int(round(rate * window_min)), idx.size)
    if run_vals.size < 3 or k <= 0:
        return {"n_points": 0}
    med = float(np.median(run_vals))
    mad = float(np.median(np.abs(run_vals - med)))
    sigma = mad / 0.6745 if mad > 1e-12 else 0.0
    if sigma <= 0.0:
        return {"n_points": 0, "sigma_ref": 0.0}
    s = factor * sigma
    sel = rng.choice(idx, size=k, replace=False)
    for i in sel:
        x = float(X[i, ci])
        if x >= med:                                   # 远离 med 的一侧优先
            v = x + s if x + s <= hi else x - s
        else:
            v = x - s if x - s >= lo else x + s
        X2[i, ci] = float(np.clip(v, lo, hi))          # 双越界兜底
    return {"n_points": int(k), "sigma_ref": sigma, "factor": factor,
            "med_run": med}


# ---------------------------------------------------------------- 内部

def _run_inside_mask(st: np.ndarray, w0: int, w1: int,
                     guard: int = _GUARD) -> np.ndarray:
    """窗口内 RUN 段内部帧掩码（排除段首尾 guard 帧与低值段）。"""
    mask = np.zeros(st.size, dtype=bool)
    for s, s0, ln in segments(st):
        if s != RUN:
            continue
        lo = max(s0 + guard, w0)
        hi = min(s0 + ln - guard, w1)
        if hi > lo:
            mask[lo:hi] = True
    return mask


def _soft_cap(v, lo: float, hi: float):
    """软墙：越界部分以半幅折返收进量程（逐帧互异，防恒定段误报）。"""
    v = np.where(v > hi, hi - 0.5 * (v - hi), v)
    v = np.where(v < lo, lo + 0.5 * (lo - v), v)
    return v
