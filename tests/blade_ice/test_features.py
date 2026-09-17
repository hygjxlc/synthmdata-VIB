"""blade_ice features：频谱前 N 显著峰提取（谐波族锚点）。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from blade_ice.features import spectrum_peaks, verify_freq


def test_spectrum_peaks_finds_harmonic_family():
    """三正弦族 30s：top3 命中 172.3/501/2008（±0.5%，插值细化）。"""
    fs, dur = 44100, 30
    t = np.arange(int(fs * dur)) / fs
    x = (1.0 * np.sin(2 * np.pi * 172.3 * t)
         + 0.12 * np.sin(2 * np.pi * 501.0 * t)
         + 0.06 * np.sin(2 * np.pi * 2008.0 * t))
    peaks = spectrum_peaks(x, fs, (20.0, 3000.0), top_n=3, min_gap=50.0)
    assert len(peaks) == 3
    for f_expect in (172.3, 501.0, 2008.0):
        hit = any(verify_freq(p, f_expect) for p in peaks)
        assert hit, f"谱峰 {peaks} 缺少 {f_expect}Hz"
