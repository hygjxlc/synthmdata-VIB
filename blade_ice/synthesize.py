"""生成：谐波族（隆起化 + 低端截断）+ 旋转周期调制 + 宽带背景 → 结冰声纹波形。

模型（规格 §4.2）：谐波族 = 中心正弦 + 高斯带噪声（真实 150-250Hz 为
宽带隆起带，非纯线谱；高斯带低端按 0.55×中心频率截断，清除无物理
机制的低频尾部泄漏）与宽带噪声同受 0.433Hz 旋转包络调制（帧能量
分位比支撑 noisecheck SNR 口径 ≥10dB），RMS 对齐标定值 + BPF 低频
分量注入（合成侧谱峰锚点）→ 削尾补偿 ×1.8 → 硬限幅 ±0.95 压 crest
（真实数据 14.8% 削波压低 crest 的同构效应，限幅不触发 AUD_CLIPPING）。
"""
from __future__ import annotations

import numpy as np

from .calibrate import CalibParams
from .features import bpf_harmonics
from .task import TaskConfig

_WEIGHTS = (1.0, 0.12, 0.06)  # 谐波族权重（主峰 172.3Hz 主导，crest 控制）
_BAND_ALPHA = 0.7             # 隆起化：高斯带噪声占比（1-alpha = 中心正弦）
_BAND_BW = 100.0              # 隆起带宽（高斯 sigma, Hz；真实隆起 100-500Hz）
_BAND_CUT = 0.55              # 高斯带低端截断（×中心频率）：bw=100 在 1.3Hz 处
                              # 尾部权重 18.6%，是 (0.5,5) 低频底主源；截断后
                              # 底 3.3e3→1.8e3（A）/ 1.7e3→0.9e3（B）（诊断 27）
_BPF_AMP = 0.016              # BPF 低频分量幅值（合成侧谱峰锚点；诊断 28 实测定标：
                              # cut 后两环境检出最小可行 0.012，取 0.016 留余量；
                              # 注入能量对 crest/RMS 影响 <0.1%，SNR 代价 <0.2dB）
_LIMIT = 0.95                 # 硬限幅电平（防 AUD_CLIPPING + 压 crest）
_CLIP_COMP = 1.8              # 限幅削尾补偿（隆起化波形实测：削后 RMS 偏差 -7.2%、
                              # crest 1.52 居中，满足 [1.35, 1.65] 标定区间）


def _harmonic_component(task: TaskConfig, calib: CalibParams, n: int) -> np.ndarray:
    """谐波族隆起带：中心正弦 + 高斯带噪声（标定频率族，权重递减；低端截断）。

    真实 150-250Hz 为宽带隆起带（非纯线谱）：纯正弦线谱使 PSD 分布
    尖化（max 6.5×真实、q75 低 65×），判据 3 PSD Wasserstein 超阈
    （14.67×→3.54× 实测）；中心正弦保留可检出性（谱峰锚点稳定命中）。
    高斯带低端截断 0.55×中心频率：bw=100 时 1.3Hz 处尾部权重 18.6%，
    为低频段 (0.5,5) 底的主源（诊断 22/27），且真实隆起无该物理延伸。
    """
    fs = task.operating.sample_rate_hz
    t = np.arange(n) / float(fs)
    rng = np.random.RandomState(task.synthesis.seed + 2)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    spec_w = np.fft.rfft(rng.normal(0.0, 1.0, n))
    x = np.zeros(n, dtype=np.float64)
    for k, f in enumerate(calib.feature_harmonics[:task.synthesis.harmonics]):
        w = _WEIGHTS[k] if k < len(_WEIGHTS) else 0.0
        mask = np.exp(-0.5 * ((freqs - f) / _BAND_BW) ** 2)
        mask[freqs < _BAND_CUT * f] = 0.0
        band = np.fft.irfft(spec_w * mask, n)
        band /= np.std(band) + 1e-12
        center = np.sin(2.0 * np.pi * f * t)
        x += w * ((1.0 - _BAND_ALPHA) * center + _BAND_ALPHA * band)
    return x


def _modulation_env(task: TaskConfig, n: int) -> np.ndarray:
    """旋转周期调制包络：1 + m·sin(2π·转频·t)，m=modulation_depth。"""
    fs = task.operating.sample_rate_hz
    t = np.arange(n) / float(fs)
    fr = task.turbine.rotor_rpm / 60.0
    return 1.0 + task.synthesis.modulation_depth * np.sin(2.0 * np.pi * fr * t)


def _bpf_component(task: TaskConfig, n: int) -> np.ndarray:
    """BPF 谐波族低频分量（合成侧 1.3Hz 锚点）。"""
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
    """合成：谐波族（隆起化）+ 整形背景（按 snr_db 缩放）→ 同受旋转包络调制 →
    总 RMS 对齐标定 → BPF 注入 → 削尾补偿 → 硬限幅 ±0.95
    （标定：削后 RMS 偏差 -7.2%、crest 1.52 居中）。"""
    fs = task.operating.sample_rate_hz
    n = int(fs * task.operating.duration_s)
    s = task.synthesis
    harmonic = _harmonic_component(task, calib, n)
    rng = np.random.RandomState(s.seed + 1)
    noise = _shaped_noise(rng, n, fs, calib.background_shape)
    noise *= calib.background_sigma
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    sig_rms = float(np.sqrt(np.mean(harmonic ** 2)))
    harmonic *= noise_rms * (10.0 ** (s.snr_db / 20.0)) / (sig_rms + 1e-12)
    env = _modulation_env(task, n)
    waveform = env * (harmonic + noise)
    waveform *= calib.overall_rms / (
        float(np.sqrt(np.mean(waveform ** 2))) + 1e-12)
    waveform += _bpf_component(task, n)
    waveform *= _CLIP_COMP
    return np.clip(waveform, -_LIMIT, _LIMIT)
