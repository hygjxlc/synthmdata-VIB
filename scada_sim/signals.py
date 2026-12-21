"""scada_sim.signals — 工况信号层（干净时序：三态基线 + 漂移 + 波动 + 导叶映射 + 过渡带）。

三层叠加（对齐设计 §5.2）：
- 段级基线：RUN ← mu_run + 段间水平抖动；STANDBY ← standby_mu + 段间抖动；
  OFF ← off_cf（13# 贴 0）
- 低频负荷漂移：OU 过程（稳态 std = drift_band·mu_run，时间常数 drift_tau_h）
  经 _DRIFT_MA 分钟居中平滑（见 _drift：防与标定 diff_std 双重计数）
- 分钟波动：AR(1) ρ=0.3，σ_eps 由低通 diff_std 反推（σ_eps = diff_std/√(2/(1+ρ))）
- 运行域均值锁定：RUN 帧时间加权均值平移锚定 mu_run（段级/漂移的有限样本
  实现偏差消除），CG 按映射同步平移——保 diff_std / 波形结构不变（见 _unit_signal）
导叶：RUN 帧 CG = slope·CF + intercept + resid 噪声；低值帧 CG = standby_cg。

过渡带（设计 §5.1「切换不是单点突变」+ 实测形态 §3.4）：
- 下降沿：k 步指数衰减（k ← trans_down_steps），首步落至 x0 − r1·(x0 − tgt)
  （r1 ← trans_down_ratio1，实测中位 0.55–0.70 → 首步即大踏步，与真实一致）；
  其余各步强制跨入低值域。
- 上升沿：1 步跳变；概率 trans_up_two_p 首帧带中间值（比例 ← trans_up_mid_ratio）。
- CG 与 CF 同帧切换——CG 归属由**帧的段状态**决定，不按 CF 值映射
  （实测：下降沿首帧 CF 6291 时 CG 已落到低值 3.79）。

实现偏差（探针实证驱动的硬口径，clean 语义 = noisecheck verdict=pass）：
1. **低值域 CG 单值化**：真实数据 11# 低值 CG 双峰（-0.42 与 3.8–9.0，切换扫掠短段），
   并置会使 TSEQ_FAN_HOLD_STABLE（CG[CF≤100] 压缩差分 ≤ 0.5）必破；统一取
   standby_cg（时间主导值，且 ≤5 满足 COUPL_FAN_STANDBY_VANE / ≤6 满足 STOP_VANE）。
2. **下降沿单次至多 1 个运行域过渡点**：SCADA_CSV_SPIKE 命中比须 ≤0.0005·n_run
   （运行域 MAD 判定）；真实数据 11#/13# 因运行域本体厚尾超限（0.00274/0.03117），
   合成侧运行域用高斯型噪声（本体 ~0 命中），故过渡点是唯一命中来源，必须逐次收紧
   （预算/次 = 0.0005·平均运行段长 ≈ 2.2–2.6，窗长无关）。
3. 量程护栏：全通道剪切至模板量程（设计 §5.1）。
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .state_machine import OFF, RUN, STANDBY, segments

AR1_RHO = 0.3                # 分钟波动 AR(1) 系数（diff std 口径反推的固定值）
_DRIFT_MA = 61               # 漂移平滑窗（= calibrate._ROLL_K，对齐 diff_std 口径）
_SB_CG_NOISE = 0.005         # 低值域 CG 噪声（HOLD_STABLE 阈值 0.5，留 100× 裕度）
_OFF_CF_NOISE = 0.05         # 停机 CF 噪声（防恒定段误报，同时贴 0）
_TGT_NOISE_FRAC = 0.15       # 过渡落点噪声（占目标值比例，5.0 保底）
_MID_FLOOR = 150.0           # 上升沿中间值保底（须 > run_threshold）
_CROSS_LO, _CROSS_HI = 0.10, 0.90   # 下降沿后续步落点比例（×run_thr）
_OBS_LEN = 60                # 过渡目标观测窗（分钟，与 calibrate 口径一致）
_RISE_OBS = 30               # 上升沿参考水平观测窗（分钟）


def sigma_eps_of(uc) -> float:
    """分钟波动 σ_eps：AR(1) 稳态 diff std = σ_eps·√(2/(1+ρ)) ← 反推低通 diff_std。"""
    return float(uc.diff_std) / float(np.sqrt(2.0 / (1.0 + AR1_RHO)))


def synthesize_clean(calib, template, states_by_unit, n: int, rng) -> np.ndarray:
    """干净时序矩阵（n × 模板数据列数），列序 = template.data_columns()。"""
    X = np.zeros((n, len(template.data_columns())), dtype=np.float64)
    for u in template.units:
        cf, cg = _unit_signal(calib.units[u], states_by_unit[u], template, rng)
        X[:, template.channel_index(u, "current")] = cf
        X[:, template.channel_index(u, "guide_vane")] = cg
    return X


# ---------------------------------------------------------------- 单台信号

def _unit_signal(uc, st: np.ndarray, template, rng
                 ) -> tuple[np.ndarray, np.ndarray]:
    n = len(st)
    cf = np.zeros(n, dtype=np.float64)
    cg = np.zeros(n, dtype=np.float64)
    for s, s0, ln in segments(st):
        sl = slice(s0, s0 + ln)
        if s == RUN:
            lvl = float(uc.mu_run) + rng.normal(0.0, float(uc.seg_level_std))
            x = lvl + _drift(ln, float(uc.drift_band) * float(uc.mu_run),
                             float(uc.drift_tau_h) * 60.0, rng)
            x = x + _ou(ln, sigma_eps_of(uc), -1.0 / float(np.log(AR1_RHO)), rng)
            cf[sl] = x
            cg[sl] = (float(uc.vane_slope) * x + float(uc.vane_intercept)
                      + rng.normal(0.0, float(uc.vane_resid_std), ln))
        elif s == STANDBY:
            lvl = float(uc.standby_mu) + rng.normal(0.0, float(uc.standby_seg_std))
            cf[sl] = lvl + rng.normal(0.0, float(uc.standby_sigma), ln)
            cg[sl] = float(uc.standby_cg) + rng.normal(0.0, _SB_CG_NOISE, ln)
        else:
            cf[sl] = float(uc.off_cf) + np.abs(rng.normal(0.0, _OFF_CF_NOISE, ln))
            cg[sl] = float(uc.standby_cg) + rng.normal(0.0, _SB_CG_NOISE, ln)
    # 运行域均值锁定（判据 3：run_mu / vane_p50 对齐）：段级水平抖动与段内
    # 漂移的有限样本实现偏差在单段轮换下达 ±5%（12# seg_level_std=625/4.9%，
    # 实测 +8.95%），平移 RUN 帧使时间加权均值精确锚定 mu_run；CG 同映射跟随。
    run = st == RUN
    if run.any():
        delta = float(cf[run].mean()) - float(uc.mu_run)
        if delta != 0.0:
            cf[run] -= delta
            cg[run] -= float(uc.vane_slope) * delta
    _transitions(cf, cg, uc, st, template, rng)
    lo, hi = template.range_of("current")
    cf = np.clip(cf, lo, hi)
    lo, hi = template.range_of("guide_vane")
    cg = np.clip(cg, lo, hi)
    return cf, cg


def _transitions(cf: np.ndarray, cg: np.ndarray, uc, st: np.ndarray,
                 template, rng) -> None:
    """段边界过渡带（就地覆盖）：RUN→低值 走衰减；低值→RUN 走跳变。"""
    segs = segments(st)
    thr = float(template.run_threshold)
    for i, (s, s0, ln) in enumerate(segs):
        prev = segs[i - 1] if i > 0 else None
        if s == RUN:
            if prev is not None and prev[0] in (STANDBY, OFF):
                _rise(cf, cg, uc, s0, ln, rng)
        elif prev is not None and prev[0] == RUN:
            _fall(cf, uc, s0, ln, thr, rng)


def _fall(cf: np.ndarray, uc, s0: int, ln: int, thr: float, rng) -> None:
    """下降沿：首步大踏步（可进运行域，单次切换至多 1 个野值点）+ 快速落底。"""
    x0 = float(cf[s0 - 1])
    tgt = float(np.median(cf[s0:s0 + min(ln, _OBS_LEN)]))
    if abs(x0 - tgt) <= 1e-9:
        return
    k = int(min(_sample_steps(uc.trans_down_steps, rng), ln))   # 不越出低值段
    if k <= 1:                       # 单帧低值段：无过渡空间，直接落至目标
        cf[s0] = tgt + _tgt_noise(tgt, rng)
        return
    r1 = float(rng.uniform(*[float(v) for v in uc.trans_down_ratio1]))
    cur = x0 - r1 * (x0 - tgt)       # 首步落点（唯一可能 >run_thr 的过渡点）
    cf[s0] = cur
    for j in range(1, k - 1):        # 中间步：强制跨入低值域（护野值预算）
        r = float(rng.uniform(*[float(v) for v in uc.trans_down_decay]))
        r_cross = (float(rng.uniform(_CROSS_LO, _CROSS_HI)) * thr - tgt) \
            / max(cur - tgt, 1e-9)
        cur = tgt + (cur - tgt) * min(r, max(r_cross, 0.0))
        cf[s0 + j] = cur
    cf[s0 + k - 1] = tgt + _tgt_noise(tgt, rng)


def _rise(cf: np.ndarray, cg: np.ndarray, uc, s0: int, ln: int, rng) -> None:
    """上升沿：1 步跳变；概率两跳时首帧取中间值（CG 同帧跟随 CF 映射）。"""
    if float(rng.random()) >= float(uc.trans_up_two_p):
        return
    ref = float(np.median(cf[s0:s0 + min(ln, _RISE_OBS)]))
    ratio = float(rng.uniform(*[float(v) for v in uc.trans_up_mid_ratio]))
    mid = max(ratio * ref, _MID_FLOOR)
    cf[s0] = mid
    cg[s0] = (float(uc.vane_slope) * mid + float(uc.vane_intercept)
              + rng.normal(0.0, float(uc.vane_resid_std)))


# ---------------------------------------------------------------- 内部

def _ou(n: int, sigma: float, tau_min: float, rng) -> np.ndarray:
    """离散 OU（= AR(1) 族）：稳态 std=sigma、时间常数 tau_min（分钟）。"""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if sigma <= 0.0 or tau_min <= 0.0:
        return np.zeros(n, dtype=np.float64)
    a = float(np.exp(-1.0 / tau_min))
    e = rng.normal(0.0, sigma * float(np.sqrt(max(1.0 - a * a, 0.0))), n)
    z0 = float(rng.normal(0.0, sigma))            # 稳态初值（免预热）
    return lfilter([1.0], [1.0, -a], e, zi=np.array([a * z0]))[0]


def _drift(n: int, sigma: float, tau_min: float, rng) -> np.ndarray:
    """低频负荷漂移：OU 经 _DRIFT_MA 分钟居中平滑。

    未平滑 OU 的分钟尺度增量（≈σ·√(2/τ)，13# 实测 18）会与标定 diff_std
    （同口径已含真实漂移残余）双重计数 —— 实测 13# 合成 ds=22.4 vs 参考
    14.25（+57%）。平滑后漂移 HF 残余 ≤2（预算 <3%），diff_std 由 AR(1) 主导。
    """
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    x = _ou(n + _DRIFT_MA, sigma, tau_min, rng)
    c = np.convolve(x, np.ones(_DRIFT_MA) / _DRIFT_MA, mode="valid")
    return c[:n]


def _sample_steps(steps, rng, default: int = 3) -> int:
    """过渡步数采样（dict[int, prob]；JSON 往返后键为 str，统一转 int）。"""
    if not steps:
        return default
    ks = sorted(int(k) for k in steps)
    ws = np.array([float(steps[str(k)]) if str(k) in steps else float(steps[k])
                   for k in ks], dtype=np.float64)
    ws = np.where(np.isfinite(ws) & (ws > 0.0), ws, 0.0)
    if ws.sum() <= 0.0:
        return default
    return int(ks[int(rng.choice(len(ks), p=ws / ws.sum()))])


def _tgt_noise(tgt: float, rng) -> float:
    return float(rng.normal(0.0, _TGT_NOISE_FRAC * max(abs(tgt), 5.0)))
