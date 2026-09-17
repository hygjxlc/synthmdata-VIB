"""标定：从真实结冰声纹提取谐波族与背景统计、谱包络。"""
from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.signal

from .features import spectrum_peaks


@dataclass
class CalibParams:
    feature_harmonics: list[float]    # 谐波族（频谱前 3 显著峰，实测 172.3/501/2008）
    background_sigma: float           # 宽带背景噪声 std（谐波族外高频带 PSD 外推）
    background_shape: np.ndarray      # 背景频谱包络（幅度权重，PSD 对齐）
    amp_range: tuple[float, float]    # 幅值范围（物理参考）
    overall_rms: float                # 全波形 RMS（合成能量对齐目标）
    reference: np.ndarray             # 标定源波形（archive 分布对齐用）


def read_wav_mono(path: str | Path) -> tuple[np.ndarray, float]:
    """读 PCM16 WAV：float64 归一化 [-1,1] 单声道样本 + 采样率。"""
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
    """低能量帧拼接的 PSD 包络（√PSD 幅度权重，归一化）。"""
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


def _background_sigma(x: np.ndarray, fs: float,
                      harmonics: list[float]) -> float:
    """宽带背景噪声 std：谐波族外高频带 PSD 密度外推。

    连续谐波信号没有安静间隙，|x|<0.5·rms 低谷法选中的是"被截断的
    谐波中间值"（实测高估约 4 倍）；谐波族 2.5× 最高频率以上的频带
    只剩噪声，白噪声假设下 sigma = sqrt(psd·fs/2)（注入真值 0.05 时
    估计 0.0500）。频带下界取 max(谐波族 2.5×, fs/8)：前 3 峰若都落在
    低阶（真实数据 108~263Hz），2.5× 仍会踩进谐波污染区，须抬高兜底。
    """
    f_psd, psd = scipy.signal.welch(x, fs, nperseg=4096)
    f_lo = 2.5 * max(harmonics) if harmonics else 0.0
    f_lo = max(f_lo, 0.125 * fs)     # 兜底：低阶峰不足以推出干净频带
    if f_lo >= 0.45 * fs:            # 极端窄带：退到上半频带
        f_lo = 0.25 * fs
    m = f_psd >= f_lo
    return float(np.sqrt(float(np.mean(psd[m])) * fs / 2.0))


def calibrate(wav_path: str | Path, sample_rate_hz: float) -> CalibParams:
    """从真实结冰声纹提取合成参数（标定+背景注入设计约束）。"""
    x, _sr = read_wav_mono(wav_path)
    harmonics = spectrum_peaks(x, sample_rate_hz, (20.0, 3000.0),
                               top_n=3, min_gap=50.0)
    rms = float(np.sqrt(np.mean(x ** 2)))
    sigma = _background_sigma(x, sample_rate_hz, harmonics)
    return CalibParams(harmonics, sigma, _background_shape(x, sample_rate_hz),
                       (float(x.min()), float(x.max())), rms, x)
