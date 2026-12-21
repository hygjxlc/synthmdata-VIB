"""gen_bt_sim.signals — 干净时序信号层（功率段级基线 + 热惯性温度 + 伴随通道）。

三层叠加（与 `scada_sim.signals` 同构口径）：
- 功率 BP：段级基线（RUN ← μ_run + 段间抖动；STANDBY ← 备用读数；OFF ← 贴 0）
  + 低频负荷漂移（OU 经 61 分钟平滑，防与标定 diff_std 双重计数）
  + 分钟波动 AR(1) ρ=0.3（σ_eps 由低通 diff_std 反推）+ 运行域均值锁定；
- 轴承温度 BT：**一阶热惯性** —— 以状态目标温度（RUN ← slope·BP+intercept，
  STANDBY/OFF ← 对应中位读数）为输入做 `y[i]=a·y[i-1]+(1-a)·target[i]`
  （a=e^(-1/τ)，τ ← 标定 bt_tau_min），再叠加慢漂移与白噪声（σ 由 bt_diff_std
  反推，diff std = √2·σ）；运行域温度中位锁定到实测 bt_run_p50；
- 伴随通道：BS/BU = BT + 分状态偏移（实测与 BT 差 < 1 ℃）；A1 = 运行域
  水平 + 与功率的线性相关 + AR(1) 波动，非运行贴停机读数。

量程护栏：全通道剪切至模板量程（与 FDL channel_layout.ranges 同口径）。
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from scada_sim.signals import AR1_RHO
from .state_machine import OFF, RUN, STANDBY, segments

_DRIFT_MA = 61               # 漂移平滑窗（= calibrate._ROLL_K，对齐 diff_std 口径）
_OFF_NOISE = 0.05            # 停机功率噪声（贴 0 但不恒定）
_SB_TEMP_JITTER = 0.3        # 低值态目标温度段级抖动（℃）
_A1_NOISE_FRAC = 0.5         # 风速噪声占标定 std 的比例（避免过强相关性）
_KNEE = 1650.0               # 功率软饱和拐点（kW）：实测 max 1844，以下保持线性
_CAP = 1849.5                # 功率输出上限（kW）：守 max_abs_diff(BP) ≤ 1900 的启机跨距
_RUN_THR = 100.0             # 运行判据（与 scada_sim.calibrate._states_of 同源）
_OFF_THR = 1.0               # 停机判据
_SB_CEIL_MARGIN = 4.0        # STANDBY 硬上界距 RUN 阈值的留白（kW）：噪声不得跨态
_SB_KNEE_SIGMA = 2.0         # 软上界拐点 = 段级水平 + 2σ（以下保持原分布）
_SB_SPAN_MIN = 4.0           # 软上界最小压缩带宽（kW）：保证 tanh 单调不冻结


def _soft_cap(x: np.ndarray, knee: float | None = None,
              cap: float | None = None) -> np.ndarray:
    """功率单调软饱和：拐点以上 tanh 压扁到 cap，不产生恒定平台。

    硬截断（np.clip）会在高负荷段留下数百帧同一数值，直接触发后验
    SCADA_CSV_FREEZE（运行域恒定 ≥60 min，clean 样本要求零 WARN）；
    tanh 严格单调且导数有界（≈0.07 kW/kW 起步），既守物理上限又不冻结。

    knee/cap 缺省用模块常量；gen_bt_sim.guards 可注入按源数据推导的值。
    """
    knee = _KNEE if knee is None else float(knee)
    cap = _CAP if cap is None else float(cap)
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    span = cap - knee
    over = np.maximum(x - knee, 0.0)
    return np.minimum(x, knee + span * np.tanh(over / span))


def _soft_ceil(x: np.ndarray, ceiling: float, knee: float) -> np.ndarray:
    """单调软上界：knee 以下不变，以上以 tanh 压扁到 ceiling 以内（不产生平台）。

    STANDBY 段必须严格落在 (off_thr, run_thr] 内，否则 _states_of 反推状态会把
    越界噪声判成 1-min RUN 段（run_len_p50 崩塌），noisecheck 也会把它们判成
    运行域野值（SCADA_CSV_SPIKE）。硬 clip 会在边界堆出平台，tanh 严格单调。
    """
    x = np.asarray(x, dtype=np.float64)
    ceil = float(ceiling)
    k = min(float(knee), ceil)
    span = ceil - k
    if span <= 1e-9:
        return np.minimum(x, ceil)
    over = np.maximum(x - k, 0.0)
    return np.where(x > k, k + span * np.tanh(over / span), x)


def _ou(n: int, sigma: float, tau_min: float, rng) -> np.ndarray:
    """离散 OU（AR(1) 族）：稳态 std=sigma、时间常数 tau_min（分钟）。"""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if sigma <= 0.0 or tau_min <= 0.0:
        return np.zeros(n, dtype=np.float64)
    a = float(np.exp(-1.0 / tau_min))
    e = rng.normal(0.0, sigma * float(np.sqrt(max(1.0 - a * a, 0.0))), n)
    z0 = float(rng.normal(0.0, sigma))
    return lfilter([1.0], [1.0, -a], e, zi=np.array([a * z0]))[0]


def _drift(n: int, sigma: float, tau_min: float, rng) -> np.ndarray:
    """低频漂移：OU 经 _DRIFT_MA 分钟居中平滑（HF 残余计入 diff_std 预算）。"""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    x = _ou(n + _DRIFT_MA, sigma, tau_min, rng)
    c = np.convolve(x, np.ones(_DRIFT_MA) / _DRIFT_MA, mode="valid")
    return c[:n]


def _power_signal(cal, states: np.ndarray, rng, *,
                  knee: float | None = None,
                  cap: float | None = None,
                  off_noise: float | None = None) -> np.ndarray:
    """BP：段级基线 + 漂移 + AR(1) 波动 + 运行域均值锁定。"""
    kn = _KNEE if knee is None else float(knee)
    cp = _CAP if cap is None else float(cap)
    on = _OFF_NOISE if off_noise is None else float(off_noise)
    n = len(states)
    cf = np.zeros(n, dtype=np.float64)
    sigma_eps = (float(cal.power_diff_std)
                 / float(np.sqrt(2.0 / (1.0 + AR1_RHO))))
    tau_ou = -1.0 / float(np.log(AR1_RHO))
    for s, s0, L in segments(states):
        sl = slice(s0, s0 + L)
        if s == RUN:
            # 段级基线封顶拐点（实测 max 1844）：守住 TSEQ_WT_POWER_SWITCH_RATE
            # max_abs_diff(BP) ≤ 1900 的物理规则（0 → 运行首帧的启机跳变）
            lvl = float(np.clip(
                float(cal.mu_run) + rng.normal(0.0, float(cal.seg_level_std)),
                300.0, kn))
            x = (lvl
                 + _drift(L, float(cal.power_drift_sigma),
                          float(cal.power_drift_tau_h) * 60.0, rng)
                 + _ou(L, sigma_eps, tau_ou, rng))
        elif s == STANDBY:
            lvl = float(cal.standby_mu) + rng.normal(0.0, float(cal.standby_seg_std))
            x = lvl + rng.normal(0.0, float(cal.standby_sigma), L)
            # 状态域分离：STANDBY 不得跨过 RUN 阈值（BD-001 备用均值 62kW 贴近 100）
            # 也不得掉进 OFF 域（否则反推状态丢段）；下界反射、上界 tanh 软压缩
            lo = _OFF_THR + 0.5
            x = np.where(x < lo, lo + np.abs(lo - x), x)
            ceil = _RUN_THR - _SB_CEIL_MARGIN
            knee = min(lvl + _SB_KNEE_SIGMA * float(cal.standby_sigma),
                       ceil - _SB_SPAN_MIN)
            x = _soft_ceil(x, ceil, knee)
        else:
            x = float(cal.off_mu) + np.abs(rng.normal(0.0, on, L))
        cf[sl] = x
    run = states == RUN
    if run.any():
        cf[run] -= float(cf[run].mean()) - float(cal.mu_run)
    # 上限走软饱和（而非 clip）：启机帧 0→运行首帧的跨距必须 < 1900
    # （TSEQ_WT_POWER_SWITCH_RATE），但截断平台会被判为运行态冻结
    return _soft_cap(cf, kn, cp)


def _ambient_signal(cal, n: int, rng) -> np.ndarray | None:
    """环境温度代理轨迹（标定源含 H3/CN 时启用）：均值 + 季节趋势 + 慢漂移。

    标定源无环境列（如 004/005）→ 返回 None，热方程退回 BT ~ BP 二元形式。
    """
    col = getattr(cal, "ambient_col", None)
    coef = float(getattr(cal, "ambient_coef", 0.0) or 0.0)
    if not col or abs(coef) < 1e-9:
        return None
    day = np.arange(n, dtype=np.float64) / 1440.0
    base = float(cal.ambient_mu) + float(cal.ambient_slope_per_day) * day
    drift = _drift(n, float(cal.ambient_drift_sigma),
                   float(cal.ambient_drift_tau_h) * 60.0, rng)
    return base + drift


def _target_temp(cal, cf: np.ndarray, states: np.ndarray, rng, *,
                 sb_temp_jitter: float | None = None,
                 ambient: np.ndarray | None = None) -> np.ndarray:
    """状态目标温度（热惯性输入）：RUN 走功率+环境映射，低值态走读数中位。"""
    jit = _SB_TEMP_JITTER if sb_temp_jitter is None else float(sb_temp_jitter)
    run = states == RUN
    t_run = float(cal.slope) * cf + float(cal.intercept)
    if ambient is not None:
        t_run = t_run + float(cal.ambient_coef) * (ambient - float(cal.ambient_mu))
    t = np.where(run, t_run, float(cal.bt_off_p50))
    t = np.where(states == STANDBY, float(cal.bt_standby_p50), t)
    # 低值态段级抖动（贴实测段间波动，不引入 60 分钟恒定段）
    for s, s0, L in segments(states):
        if s != RUN:
            t[s0:s0 + L] += rng.normal(0.0, jit)
    return t


def _thermal_signal(cal, cf: np.ndarray, states: np.ndarray, n: int,
                    rng, *, sb_temp_jitter: float | None = None) -> np.ndarray:
    """BT：一阶热惯性 + 慢漂移 + 白噪声 + 运行域中位锁定（含环境项）。"""
    ambient = _ambient_signal(cal, n, rng)
    target = _target_temp(cal, cf, states, rng, sb_temp_jitter=sb_temp_jitter,
                          ambient=ambient)
    a = float(np.exp(-1.0 / max(float(cal.bt_tau_min), 1.0)))
    bt = lfilter([1.0 - a], [1.0, -a], target,
                 zi=np.array([a * float(target[0])]))[0]
    bt = bt + _drift(n, float(cal.bt_drift_sigma),
                     float(cal.bt_drift_tau_h) * 60.0, rng)
    bt = bt + rng.normal(0.0, float(cal.bt_diff_std) / np.sqrt(2.0), n)
    run = states == RUN
    if run.any():
        bt += float(cal.bt_run_p50) - float(np.median(bt[run]))
    return bt


def _wind_signal(cal, cf: np.ndarray, states: np.ndarray, rng, *,
                 a1_noise_frac: float | None = None) -> np.ndarray:
    """A1：运行域水平 + 功率相关 + AR(1)；非运行贴停机读数。"""
    n = len(cf)
    w = cal.wind or {}
    frac = _A1_NOISE_FRAC if a1_noise_frac is None else float(a1_noise_frac)
    run = states == RUN
    base = float(w.get("run_p50", 0.0))
    slope = float(w.get("slope_vs_power", 0.0))
    a1 = base + slope * (cf - float(cal.mu_run))
    a1 = a1 + _ou(n, frac * float(w.get("run_sigma", 0.0)),
                  -1.0 / float(np.log(AR1_RHO)), rng)
    out = np.where(run, a1, float(w.get("off_p50", 0.0)))
    out = np.where(~run, out + np.abs(rng.normal(0.0, 0.1, n)), out)
    return out


def synthesize_clean(cal, template, states: np.ndarray, n: int, rng, *,
                     knee: float | None = None,
                     cap: float | None = None,
                     off_noise: float | None = None,
                     sb_temp_jitter: float | None = None,
                     a1_noise_frac: float | None = None) -> np.ndarray:
    """干净时序矩阵（n × 模板数据列数），列序 = template.data_columns()。

    守卫参数缺省用现役常量；由 gen_bt_sim.guards 注入即可按机型自适应。
    """
    cols = template.all_channel_indices()
    X = np.zeros((n, len(template.data_columns())), dtype=np.float64)
    cf = _power_signal(cal, states, rng, knee=knee, cap=cap, off_noise=off_noise)
    bt = _thermal_signal(cal, cf, states, n, rng, sb_temp_jitter=sb_temp_jitter)
    X[:, cols["BP"]] = cf
    X[:, cols["BT"]] = bt
    for name, comp in cal.companions.items():
        delta = np.where(states == RUN, comp.run_delta,
                         np.where(states == STANDBY, comp.standby_delta,
                                  comp.off_delta))
        X[:, cols[comp.column]] = bt + delta + rng.normal(0.0, comp.sigma, n)
    X[:, cols["A1"]] = _wind_signal(cal, cf, states, rng,
                                    a1_noise_frac=a1_noise_frac)

    for key, (lo, hi) in template.ranges.items():
        col = cols[template.companion[key] if key in template.companion else
                   template.columns[cal.unit][key]]
        X[:, col] = np.clip(X[:, col], lo, hi)
    return X
