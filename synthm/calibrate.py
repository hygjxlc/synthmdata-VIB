"""标定：从 CWRU 真实故障波形辨识共振频率与背景统计。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


@dataclass
class CalibParams:
    resonance_hz: float            # 共振带中心频率（传递路径）
    background_sigma: float        # 低能量段（冲击间隙）噪声 std
    amp_range: tuple[float, float]  # 幅值范围（min, max）
    overall_rms: float             # 全波形 RMS（合成能量对齐目标）
    reference: np.ndarray          # 标定源波形（archive 分布对齐用）


def calibrate(parquet_path: str | Path, sample_rate_hz: float) -> CalibParams:
    """读 CWRU parquet 的 drive_end 通道：FFT 高频峰定共振带，
    低能量段（|x| < 0.5·rms）统计背景噪声。"""
    table = pq.read_table(str(parquet_path))
    x = np.asarray(table.column("drive_end")[0].as_py(), dtype=np.float64)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sample_rate_hz)
    band = freqs >= 1000.0  # 共振带在 1kHz 以上
    fn = float(freqs[band][np.argmax(spec[band])])
    rms = float(np.sqrt(np.mean(x ** 2)))
    low = np.abs(x) < 0.5 * rms
    sigma = float(np.std(x[low]))
    return CalibParams(fn, sigma, (float(x.min()), float(x.max())), rms, x)
