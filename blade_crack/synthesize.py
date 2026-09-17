"""生成：冲击串 + BPF 谐波族 + 背景注入 → 开裂声纹波形。

synth_fn(task, calib) -> waveform 是算法可替换接口（synthm 同构）：
换深度生成算法时五步流程、留痕、约束全部不动。
"""
from __future__ import annotations

import numpy as np

from .calibrate import CalibParams
from .features import bpf_harmonics
from .task import TaskConfig

_IMPACT_DECAY = 0.25  # β=2π·fn·0.25：τ≈8.4ms 低阻尼振铃（真实验证口径）
_IMPACT_HZ = 11.4     # 冲击重复率设计锚点（V52 叶片开裂特征；标定值仅参考输出）
_STRONG_FRAC = 0.70   # 强冲击比例（重尾幅度分布：多数弱+少数强 → crest≈11）
_BPF_AMP = 0.006      # BPF 基频幅值（须压过低频带随机结构 ~0.004 级干扰才成 argmax）
_PEAK_GUARD = 0.95    # 波形峰值护栏（防 AUD_CLIPPING）


def _impact_train(impact_rate_hz: float, resonance_hz: float, fs: float,
                  n: int, seed: int, harmonics: int) -> np.ndarray:
    """周期性指数衰减正弦冲击串（McFadden & Smith 冲击响应模型）。

    三个与真实声纹对齐的结构要素（经验证）：
    - per-impact 随机载波初相位：打散周期线谱相干 → Welch PSD 峰落回
      共振频率（否则被 11.4Hz 谐波网格抬峰逃逸到 21-150Hz）
    - 谐波 1/h 加权：基频分音谱峰主导（等幅时三谐波峰近等高，argmax 跳变）
    - 重尾幅度分布：70% 强 + 30% 弱冲击 → RMS 降至 crest≈11 锚点

    逐冲击计算振荡核（相位随机不可复用）；低阻尼 β 下支撑约 3400 样本。
    """
    rng = np.random.RandomState(seed)
    x = np.zeros(n, dtype=np.float64)
    period = 1.0 / impact_rate_hz
    beta = 2.0 * np.pi * resonance_hz * _IMPACT_DECAY
    support = int(np.ceil(9.21 / beta * fs))
    t = np.arange(support) / float(fs)
    tail = np.exp(-beta * t)
    weights = [1.0 / h for h in range(1, harmonics + 1)]
    t0 = 0.0
    while t0 < (n - 1) / fs:
        k = int(round(t0 * fs))
        if rng.uniform() < _STRONG_FRAC:
            amp = rng.uniform(0.8, 1.2)
        else:
            amp = rng.uniform(0.0, 0.25)
        phi = rng.uniform(0.0, 2.0 * np.pi)
        osc = np.zeros(support, dtype=np.float64)
        for h, wh in enumerate(weights, start=1):
            osc += wh * np.sin(2.0 * np.pi * h * resonance_hz * t + phi * h)
        end = min(k + support, n)
        x[k:end] += amp * tail[:end - k] * osc[:end - k]
        t0 += period
    return x


def _bpf_component(task: TaskConfig, n: int) -> np.ndarray:
    """BPF 谐波族低频分量（合成侧 1.3Hz 锚点，30s FFT bin 0.033Hz 整数命中）。"""
    fs = task.operating.sample_rate_hz
    t = np.arange(n) / float(fs)
    x = np.zeros(n, dtype=np.float64)
    for k, f in enumerate(bpf_harmonics(task.turbine, task.synthesis.harmonics)):
        x += _BPF_AMP / (k + 1) * np.sin(2.0 * np.pi * f * t)
    return x


def _shaped_noise(rng: np.random.RandomState, n: int, fs: float,
                  shape: np.ndarray) -> np.ndarray:
    """白噪声 → 频域按标定谱包络整形 → 归一 std（PSD 对齐）。"""
    white = rng.normal(0.0, 1.0, n)
    freqs_shape = np.linspace(0.0, fs / 2.0, len(shape))
    freqs_fft = np.fft.rfftfreq(n, 1.0 / fs)
    weights = np.interp(freqs_fft, freqs_shape, shape)
    shaped = np.fft.irfft(np.fft.rfft(white) * weights, n)
    return shaped / (np.std(shaped) + 1e-12)


def synth_fn(task: TaskConfig, calib: CalibParams) -> np.ndarray:
    """合成：冲击串（设计锚点冲击率 + 标定共振）→ 信号按 snr_db 相对背景缩放 →
    总 RMS 对齐标定 overall_rms → BPF 注入 → peak 护栏（≤0.95）。

    冲击重复率用设计锚点 _IMPACT_HZ=11.4Hz（V52 叶片开裂特征，标定值仅参考）：
    真实信号包络谱主峰 3.54Hz 系风噪低频主导（6 口径复核无 11.4Hz 成分），
    沿用它 crest≈18.3 / rms 偏差 -42% 违反统计区间；设计锚点下实测
    crest≈10.7 / rms 偏差≈1.3%。
    """
    fs = task.operating.sample_rate_hz
    n = int(fs * task.operating.duration_s)
    s = task.synthesis
    signal = _impact_train(_IMPACT_HZ, calib.resonance_hz, fs, n,
                           seed=s.seed, harmonics=s.harmonics)
    rng = np.random.RandomState(s.seed + 1)
    noise = _shaped_noise(rng, n, fs, calib.background_shape)
    noise *= calib.background_sigma
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    sig_rms = float(np.sqrt(np.mean(signal ** 2)))
    signal *= noise_rms * (10.0 ** (s.snr_db / 20.0)) / (sig_rms + 1e-12)
    waveform = signal + noise
    waveform *= calib.overall_rms / (
        float(np.sqrt(np.mean(waveform ** 2))) + 1e-12)
    waveform += _bpf_component(task, n)
    peak = float(np.max(np.abs(waveform)))
    if peak > _PEAK_GUARD:
        waveform *= _PEAK_GUARD / peak
    return waveform
