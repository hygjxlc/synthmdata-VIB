"""B 族算法核心：轴承特征频率闭式公式（Randall 教科书几何推导）。"""
from __future__ import annotations

import numpy as np


def characteristic_frequencies(n_balls: int, ball_diameter_mm: float,
                               pitch_diameter_mm: float,
                               contact_angle_deg: float,
                               shaft_rpm: float) -> dict:
    """BPFO/BPFI/BSF/FTF（Hz）。

    fr = 转频；BSF 为滚珠自转频率；球缺陷冲击重复率 = 2×BSF
    （缺陷交替接触内外圈，CWRU 论文表值 141.2Hz 即此口径）。
    """
    fr = shaft_rpm / 60.0
    d, D = ball_diameter_mm, pitch_diameter_mm
    alpha = np.deg2rad(contact_angle_deg)
    ratio = (d / D) * np.cos(alpha)
    bpfo = (n_balls / 2.0) * fr * (1.0 - ratio)
    bpfi = (n_balls / 2.0) * fr * (1.0 + ratio)
    bsf = (D / (2.0 * d)) * fr * (1.0 - ratio ** 2)
    ftf = (fr / 2.0) * (1.0 - ratio)
    return {"bpfo": bpfo, "bpfi": bpfi, "bsf": bsf, "ftf": ftf}


def synth_fault_waveform(fault_freq: float, fn_hz: float, fs: float,
                         n_samples: int, seed: int, jitter_pct: float = 0.0,
                         harmonics: int = 1) -> np.ndarray:
    """冲击序列：周期 1/fault_freq 的指数衰减正弦冲击（McFadden & Smith 1984）。

    x(t) = Σ_k A_k · e^{-β(t-τ_k)} · Σ_h sin(2π·h·fn·(t-τ_k))，t ≥ τ_k；
    τ_k 带高斯 jitter（模拟转速波动）；A_k 随机幅值调制（0.8~1.2）。
    """
    rng = np.random.RandomState(seed)
    t = np.arange(n_samples) / float(fs)
    x = np.zeros(n_samples, dtype=np.float64)
    period = 1.0 / fault_freq
    beta = 2.0 * np.pi * fn_hz * 0.05  # 衰减：约 20 个共振周期
    t0 = 0.0
    while t0 < t[-1]:
        tk = t0 + rng.normal(0.0, jitter_pct / 100.0 * period)
        if 0.0 <= tk < t[-1]:
            amp = rng.uniform(0.8, 1.2)
            dur_raw = t - tk
            mask = dur_raw >= 0.0
            # exp 用裁剪值：避免 exp(+β·|dur|) 溢出为 inf（inf*0=nan 污染波形）；
            # mask/osc 仍用原始 dur，冲击前部分由 mask 置零
            dur = np.maximum(dur_raw, 0.0)
            osc = np.zeros(n_samples, dtype=np.float64)
            for h in range(1, harmonics + 1):
                osc += np.sin(2.0 * np.pi * h * fn_hz * dur_raw)
            x += amp * np.exp(-beta * dur) * osc * mask
        t0 += period
    return x
