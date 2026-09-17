"""生成：谐波族 + 旋转周期调制 + 宽带背景 → 结冰声纹波形。

模型（规格 §4.2）：谐波族（172.3/501/2008Hz 权重递减）与宽带噪声
同受 0.433Hz 旋转包络调制（帧能量分位比支撑 noisecheck SNR 口径
≥10dB），RMS 对齐标定值 → 削尾补偿 ×1.55 → 硬限幅 ±0.95 压 crest
（真实数据 14.8% 削波压低 crest 的同构效应，限幅不触发 AUD_CLIPPING）。
"""
from __future__ import annotations

import numpy as np

from .calibrate import CalibParams
from .features import bpf_harmonics
from .task import TaskConfig

_WEIGHTS = (1.0, 0.12, 0.06)  # 谐波族权重（主峰 172.3Hz 主导，crest 控制）
_BPF_AMP = 0.002              # BPF 低频分量幅值（合成侧谱峰验证锚点）
_LIMIT = 0.95                 # 硬限幅电平（防 AUD_CLIPPING + 压 crest）
_CLIP_COMP = 1.55             # 限幅削尾补偿（标定实测：削后 RMS 偏差 -3~-5%、
                              # crest 1.41~1.46；精确对齐会使 crest 贴 1.35 下限）


def _harmonic_component(task: TaskConfig, calib: CalibParams, n: int) -> np.ndarray:
    """谐波族正弦叠加（标定频率族，权重递减）。"""
    fs = task.operating.sample_rate_hz
    t = np.arange(n) / float(fs)
    x = np.zeros(n, dtype=np.float64)
    for k, f in enumerate(calib.feature_harmonics[:task.synthesis.harmonics]):
        w = _WEIGHTS[k] if k < len(_WEIGHTS) else 0.0
        x += w * np.sin(2.0 * np.pi * f * t)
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
    """合成：谐波族 + 整形背景（按 snr_db 缩放）→ 同受旋转包络调制 →
    总 RMS 对齐标定 → BPF 注入 → 削尾补偿 → 硬限幅 ±0.95
    （标定：削后 RMS 偏差 -3~-5%、crest 1.41~1.46 居中）。"""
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
