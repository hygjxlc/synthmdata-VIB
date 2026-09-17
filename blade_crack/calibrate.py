"""标定：从真实开裂声纹提取冲击重复率/共振频率/背景统计与谱包络。"""
from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.signal

from .features import envelope_spectrum_peak, welch_spectrum_peak


@dataclass
class CalibParams:
    impact_rate_hz: float            # 冲击重复率（包络谱主峰，参考输出；合成以设计锚点 11.4Hz 为准）
    resonance_hz: float              # 共振带中心频率（Welch PSD 主峰，实测 75.4Hz）
    background_sigma: float          # 低能量段噪声 std（SNR 缩放基准）
    background_shape: np.ndarray     # 背景频谱包络（幅度权重，PSD 对齐）
    amp_range: tuple[float, float]   # 幅值范围（物理参考）
    overall_rms: float               # 全波形 RMS（合成能量对齐目标）
    reference: np.ndarray            # 标定源波形（archive 分布对齐用）


def read_wav_mono(path: str | Path) -> tuple[np.ndarray, float]:
    """读 PCM16 WAV：float64 归一化 [-1,1] 单声道样本 + 采样率。

    与 writeback.read_wav 同构（读方向），独立实现保持模块边界。
    """
    with wave.open(str(path), "rb") as w:
        n_ch = w.getnchannels()
        sampwidth = w.getsampwidth()
        sr = float(w.getframerate())
        raw = w.readframes(w.getnframes())
    if sampwidth != 2:
        raise ValueError(f"仅支持 PCM16 WAV（sampwidth={sampwidth}）")
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch)[:, 0]
    return arr, sr


def _background_shape(x: np.ndarray, fs: float, frame: int = 2048) -> np.ndarray:
    """低能量帧拼接的 PSD 包络（√PSD 幅度权重，归一化）。

    合成背景按此形状频域整形 → PSD 对齐（判据 3：Wasserstein ≤ 自对比×10）。
    """
    rms_all = float(np.sqrt(np.mean(x ** 2)))
    seg = []
    for i in range(len(x) // frame):
        f = x[i * frame:(i + 1) * frame]
        if float(np.sqrt(np.mean(f ** 2))) < 0.5 * rms_all:
            seg.append(f)
    bg = np.concatenate(seg) if seg else x[:frame]
    _, psd = scipy.signal.welch(bg, fs, nperseg=frame)
    shape = np.sqrt(psd)
    return (shape / (np.mean(shape) + 1e-12)).astype(np.float64)


def calibrate(wav_path: str | Path, sample_rate_hz: float) -> CalibParams:
    """从真实开裂声纹提取合成参数（标定+背景注入设计约束）。"""
    x, _sr = read_wav_mono(wav_path)
    impact = envelope_spectrum_peak(x, sample_rate_hz)
    resonance = welch_spectrum_peak(x, sample_rate_hz, (20.0, 500.0))
    rms = float(np.sqrt(np.mean(x ** 2)))
    low = np.abs(x) < 0.5 * rms
    sigma = float(np.std(x[low]))
    return CalibParams(impact, resonance, sigma,
                       _background_shape(x, sample_rate_hz),
                       (float(x.min()), float(x.max())), rms, x)
