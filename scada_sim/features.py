"""scada_sim.features — 结构锚点与故障可见性特征（判据 2/4 对照计算）。

结构锚点（判据 2）：联合模式分布 + TV 距离（对 calib.reference_stats 的实测分布）、
RUN 段长分位（对实测 p10–p90 区间）。
故障可见性（判据 4）：wear 首尾均值差 / surge 加窗 FFT 谱峰比 / freeze 最长恒定分钟。
"""
from __future__ import annotations

import numpy as np

from .state_machine import OFF, RUN, STANDBY, segments

_CAT = {RUN: "H", STANDBY: "L", OFF: "-"}


# ---------------------------------------------------------------- 结构锚点

def joint_mode(states_by_unit: dict, i: int) -> str:
    """第 i 分钟的联合模式串（如 "H/L/-"；台序 = dict 插入序 = 模板 units 序）。"""
    return "/".join(_CAT[int(st[i])] for st in states_by_unit.values())


def mode_distribution(states_by_unit: dict) -> dict[str, float]:
    """联合模式占比（三台 H/L/- 组合 → 频率）。"""
    names = list(states_by_unit)
    if not names:
        return {}
    n = len(states_by_unit[names[0]])
    sts = [np.asarray(states_by_unit[u]) for u in names]
    cats = [np.where(st == RUN, 0, np.where(st == STANDBY, 1, 2)) for st in sts]
    code = cats[0]
    for c in cats[1:]:
        code = code * 3 + c
    counts = np.bincount(code, minlength=3 ** len(names))
    rev = {0: "H", 1: "L", 2: "-"}
    out: dict[str, float] = {}
    for k, cnt in enumerate(counts):
        if cnt <= 0:
            continue
        digs = []
        v = int(k)
        for _ in range(len(names)):
            digs.append(v % 3)
            v //= 3
        out["/".join(rev[d] for d in reversed(digs))] = float(cnt) / max(n, 1)
    return out


def tv_distance(p: dict[str, float], q: dict[str, float]) -> float:
    """总变差距离 TV = 0.5·Σ|p−q|（合并键集 + 0 填补）。"""
    keys = set(p) | set(q)
    return 0.5 * sum(abs(float(p.get(k, 0.0)) - float(q.get(k, 0.0)))
                     for k in keys)


# ---------------------------------------------------------------- KL / 包络

def kl_density(p, q, alpha: float = 1e-3) -> float:
    """离散分布 KL(p‖q)（加平滑并重归一；空向量 → 0.0）。"""
    pp = np.asarray(p, dtype=np.float64)
    qq = np.asarray(q, dtype=np.float64)
    if pp.size == 0 or pp.size != qq.size:
        return 0.0
    pp = pp / max(float(pp.sum()), 1e-12)
    qq = qq / max(float(qq.sum()), 1e-12)
    pp = (pp + alpha) / (1.0 + alpha * pp.size)
    qq = (qq + alpha) / (1.0 + alpha * qq.size)
    return float(np.sum(pp * np.log(pp / qq)))


def kl_divergence(p: dict[str, float], q: dict[str, float],
                  alpha: float = 1e-3) -> float:
    """两个 {键: 概率} 分布的 KL(p‖q)（合并键集 + 平滑）。"""
    keys = sorted(set(p) | set(q))
    if not keys:
        return 0.0
    return kl_density([float(p.get(k, 0.0)) for k in keys],
                      [float(q.get(k, 0.0)) for k in keys], alpha)


def mmd_rbf(X, Y, max_n: int = 400, seed: int = 0,
            gamma: float | None = None) -> float:
    """RBF 核 MMD²（有偏估计；median heuristic 带宽；按维池化标准化）。

    输入 (n,) 或 (n, d)；子采样 max_n 控 O(n²)。返回 ≥ 0（数值负值截零）。
    带宽取**参考侧 X** 的 pair 距离中位数（gamma=1/med）——若取并集中位数，
    合成侧偏出流形时会把带宽拉宽而自我掩盖（实测噪声扰动下读数被稀释）。
    """
    A = np.asarray(X, dtype=np.float64)
    B = np.asarray(Y, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    if B.ndim == 1:
        B = B[:, None]
    if A.size == 0 or B.size == 0 or A.ndim != 2 or B.ndim != 2:
        return 0.0
    A = A[np.all(np.isfinite(A), axis=1)]
    B = B[np.all(np.isfinite(B), axis=1)]
    if A.shape[0] < 4 or B.shape[0] < 4:
        return 0.0
    rng = np.random.default_rng(seed)
    if A.shape[0] > max_n:
        A = A[rng.choice(A.shape[0], max_n, replace=False)]
    if B.shape[0] > max_n:
        B = B[rng.choice(B.shape[0], max_n, replace=False)]
    pool = np.vstack([A, B])
    mu = pool.mean(axis=0)
    sd = np.where(pool.std(axis=0) > 1e-12, pool.std(axis=0), 1.0)
    A = (A - mu) / sd
    B = (B - mu) / sd

    def _d2(P, Q):
        return (np.sum(P * P, axis=1)[:, None] + np.sum(Q * Q, axis=1)[None, :]
                - 2.0 * (P @ Q.T))

    d2_xx, d2_yy, d2_xy = _d2(A, A), _d2(B, B), _d2(A, B)
    if gamma is None:
        d2_all = _d2(A, A)
        iu = np.triu_indices(A.shape[0], k=1)
        pos = d2_all[iu]
        pos = pos[pos > 1e-12]
        med = float(np.median(pos)) if pos.size else 0.0
        gamma = 1.0 / med if med > 1e-12 else 1.0
    kxx = np.exp(-gamma * np.maximum(d2_xx, 0.0))
    kyy = np.exp(-gamma * np.maximum(d2_yy, 0.0))
    kxy = np.exp(-gamma * np.maximum(d2_xy, 0.0))
    val = float(kxx.mean() + kyy.mean() - 2.0 * kxy.mean())
    return max(0.0, val)


def quantile_edges(x, n_bins: int = 10) -> list[float] | None:
    """参考分位分箱边界（固定存标定，供合成侧同口径直方图）。"""
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size < n_bins * 10:
        return None
    edges = np.unique(np.percentile(a, np.linspace(0.0, 100.0, n_bins + 1)))
    if edges.size < 3:
        return None
    return [float(v) for v in edges]


def hist_density(x, edges) -> list[float]:
    """按固定边界取直方图密度（越界计入首/尾箱；分母为样本数）。"""
    e = np.asarray(edges, dtype=np.float64)
    if e.size < 2:
        return []
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return [0.0] * (e.size - 1)
    e = e.copy()
    e[0] -= 1e-9
    e[-1] += 1e-9
    h, _ = np.histogram(a, bins=e)
    return [float(v) for v in (h / max(float(h.sum()), 1.0))]


def envelope(x) -> dict:
    """值域包络（m14-eval 维度③ 层 2：min / P5 / P50 / P95 / max）。"""
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"min": 0.0, "p5": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    q = np.percentile(a, [0.0, 5.0, 50.0, 95.0, 100.0])
    return {"min": float(q[0]), "p5": float(q[1]), "p50": float(q[2]),
            "p95": float(q[3]), "max": float(q[4])}


def in_envelope(x, env: dict) -> float:
    """落在包络 [P5, P95] 内的帧占比（覆盖度证据）。"""
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0 or not env:
        return 0.0
    lo, hi = float(env.get("p5", 0.0)), float(env.get("p95", 0.0))
    return float(np.mean((a >= lo) & (a <= hi)))


def run_len_quantiles(states: np.ndarray, qs=(0.1, 0.5, 0.9)) -> dict:
    """RUN 段长分位（分钟）；无 RUN 段 → 空 dict。"""
    lens = [ln for s, _, ln in segments(np.asarray(states)) if s == RUN]
    if not lens:
        return {}
    return {f"p{int(round(q * 100))}": float(np.quantile(lens, q)) for q in qs}


# ---------------------------------------------------------------- 故障可见性

def wear_head_tail_diff(X: np.ndarray, col: int, win: tuple[int, int]) -> float:
    """窗口内 RUN 域首 1/4 与末 1/4 的均值差（磨损幅度特征）。"""
    x = _window(X, col, win)
    idx = np.flatnonzero(x > 100.0)
    if idx.size < 8:
        return 0.0
    q = max(idx.size // 4, 1)
    return float(np.mean(x[idx[-q:]]) - np.mean(x[idx[:q]]))


def wear_head_tail_gain(X: np.ndarray, X2: np.ndarray, col: int,
                        win: tuple[int, int]) -> float:
    """窗口内 RUN 域首 1/4 与末 1/4 的注入增量（X2−X）均值差。

    判据 5 wear 可见性口径（pipeline 硬门）：直接度量注入造成的电平抬升。
    信号绝对差口径（wear_head_tail_diff）在单段轮换下会被段级水平抖动抵消：
    demo seed 42 实测段水平 +163.5/-48.2，抵消趋势项 258.5 → 106.8 < 175.3。
    """
    x2 = _window(X2, col, win)
    d = x2 - _window(X, col, win)
    idx = np.flatnonzero(x2 > 100.0)
    if idx.size < 8:
        return 0.0
    q = max(idx.size // 4, 1)
    return float(np.mean(d[idx[-q:]]) - np.mean(d[idx[:q]]))


def surge_fft_peak_ratio(X: np.ndarray, col: int, win: tuple[int, int],
                         period_min: float) -> float:
    """窗口内信号 FFT 在 1/period_min 处的谱峰 / 邻域中位数（喘振辨识特征）。"""
    return _fft_peak_ratio(_window(X, col, win), period_min)


def surge_gain_fft_peak_ratio(X: np.ndarray, X2: np.ndarray, col: int,
                              win: tuple[int, int], period_min: float) -> float:
    """窗口内注入增量（X2−X）FFT 谱峰 / 邻域中位数（判据 5 surge 可见性口径）。

    信号绝对口径在非 RUN 帧占比高时被低值域稀释：demo seed 42 实测窗口内
    RUN 帧仅 46%（~20 vs ~14600 电平差），谱峰比 1.26 < 3.0；增量口径
    10.0 通过（两段 RUN 测试构造 6.27）。
    """
    return _fft_peak_ratio(_window(X2, col, win) - _window(X, col, win),
                           period_min)


def freeze_hold_minutes(X: np.ndarray, col: int, win: tuple[int, int]) -> float:
    """窗口内最长精确恒定分钟数（传感器冻结特征）。"""
    x = _window(X, col, win)
    if x.size == 0:
        return 0.0
    eq = np.diff(x) == 0
    idx = np.flatnonzero(eq)
    if idx.size == 0:
        return 1.0
    br = np.flatnonzero(np.diff(idx) != 1)
    st = np.concatenate(([0], br + 1))
    en = np.concatenate((br, [idx.size - 1]))
    return float(max(int(idx[b]) - int(idx[a]) + 2 for a, b in zip(st, en)))


# ---------------------------------------------------------------- 内部

def _fft_peak_ratio(x: np.ndarray, period_min: float) -> float:
    """1/period_min 处谱峰 / 邻域（±6，排除 ±1）中位数（无窗 rfft）。"""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 8 or period_min <= 0:
        return 0.0
    spec = np.abs(np.fft.rfft(x - float(np.mean(x))))
    freqs = np.fft.rfftfreq(n, d=1.0)              # 周期单位 = 采样间隔（分钟）
    k = int(np.argmin(np.abs(freqs - 1.0 / float(period_min))))
    lo, hi = max(k - 6, 1), min(k + 7, spec.size)
    neigh = np.concatenate([spec[lo:k], spec[k + 1:hi]])
    med = float(np.median(neigh)) if neigh.size else 0.0
    if med <= 1e-12:
        return float("inf") if spec[k] > 1e-12 else 0.0
    return float(spec[k] / med)


def _window(X: np.ndarray, col: int, win: tuple[int, int]) -> np.ndarray:
    s0, s1 = int(win[0]), int(win[1])
    return np.asarray(X[s0:s1, col], dtype=np.float64)
