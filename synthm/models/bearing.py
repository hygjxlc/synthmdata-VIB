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
                         harmonics: int = 1,
                         modulation_index: float = 0.0,
                         modulation_freq_hz: float = 0.0) -> np.ndarray:
    """冲击序列：周期 1/fault_freq 的指数衰减正弦冲击（McFadden & Smith 1984）。

    x(t) = Σ_k A_k · e^{-β(t-τ_k)} · Σ_h sin(2π·h·fn·(t-τ_k))，t ≥ τ_k；
    τ_k 带高斯 jitter（模拟转速波动）。

    幅值调制（2026-12 增加，补三位置机理差异）
    ----------------------------------------
    缺陷所在位置不同，冲击幅值随不同的轴系频率调制：
    - 外圈：缺陷固定在载荷区，幅值不调制 → modulation_index = 0
    - 内圈：缺陷随轴旋转进出载荷区，幅值随转频 fr 调制
    - 滚动体：随保持架频率 FTF 调制

    A_k = U(0.8, 1.2) · [1 + m·cos(2π·fm·τ_k)]

    调制取「冲击发生时刻」而不是连续时间 t：被调制的是每次冲击的能量，
    不是载波。用连续 t 会在冲击间隙留下调制痕迹，包络谱出现虚假边带。
    相位固定为 0——包络谱只看频率位置，初相对判别无影响。
    """
    rng = np.random.RandomState(seed)
    t = np.arange(n_samples) / float(fs)
    x = np.zeros(n_samples, dtype=np.float64)
    period = 1.0 / fault_freq
    beta = 2.0 * np.pi * fn_hz * 0.05  # 衰减：约 20 个共振周期
    m = float(np.clip(modulation_index, 0.0, 1.0))
    fm = float(max(modulation_freq_hz, 0.0))
    t0 = 0.0
    while t0 < t[-1]:
        tk = t0 + rng.normal(0.0, jitter_pct / 100.0 * period)
        if 0.0 <= tk < t[-1]:
            amp = rng.uniform(0.8, 1.2)
            if m > 0.0 and fm > 0.0:
                amp *= 1.0 + m * np.cos(2.0 * np.pi * fm * tk)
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


def default_modulation(location: str, modulation_override: float | None = None,
                       ) -> float:
    """按故障位置给默认调制深度（外圈 0，内圈/滚动体 0.4）。

    0.4 取自工程经验：内圈故障包络谱边带幅值通常是主峰的 30%–50%，
    完全对称调制（m=1）会在某些相位让冲击幅值降到 0，真实轴承不会。
    """
    if modulation_override is not None:
        return float(np.clip(modulation_override, 0.0, 1.0))
    return 0.0 if location == "outer_race" else 0.4


def modulation_frequency(location: str, shaft_rpm: float, f: dict) -> float:
    """调制频率：内圈随转频 fr，滚动体随保持架 FTF，外圈无调制。"""
    if location == "inner_race":
        return shaft_rpm / 60.0
    if location == "ball":
        return float(f["ftf"])
    return 0.0
