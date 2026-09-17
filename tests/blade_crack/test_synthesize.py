"""blade_crack synthesize：三层锚点（BPF/冲击/共振）+ 护栏 + 统计区间。"""
import numpy as np

from blade_crack.features import (envelope_spectrum_peak, spectrum_peak,
                                  verify_freq, welch_spectrum_peak)
from blade_crack.synthesize import synth_fn

_PEAK_GUARD = 0.95
_CREST_LO, _CREST_HI = 10.08, 12.32   # 标定 crest 11.2 ±10%


def test_synth_bpf_anchor(task, calib_params):
    """判据 2 合成侧 BPF：低频段谱峰命中 1.3Hz（Vestas V52 3 叶片 26rpm）。"""
    x = synth_fn(task, calib_params)
    peak = spectrum_peak(x, 44100.0, (0.5, 5.0))
    assert verify_freq(peak, 1.3), f"BPF 谱峰 {peak:.3f}Hz"


def test_synth_impact_anchor(task, calib_params):
    """判据 2 故障特征：包络谱峰命中标定冲击重复率 ±0.5%。"""
    x = synth_fn(task, calib_params)
    peak = envelope_spectrum_peak(x, 44100.0)
    assert verify_freq(peak, calib_params.impact_rate_hz), \
        f"包络谱峰 {peak:.3f}Hz vs 标定 {calib_params.impact_rate_hz:.2f}Hz"


def test_synth_resonance_anchor(task, calib_params):
    """判据 2 故障特征：Welch PSD 带内峰命中标定共振频率 ±0.5%
    （与 calibrate 标定口径一致；全时长 FFT 会被 11.4Hz 线谱抬峰逃逸）。"""
    x = synth_fn(task, calib_params)
    peak = welch_spectrum_peak(x, 44100.0, (50.0, 200.0))
    assert verify_freq(peak, calib_params.resonance_hz), \
        f"共振 PSD 峰 {peak:.3f}Hz vs 标定 {calib_params.resonance_hz:.2f}Hz"


def test_synth_peak_guard(task, calib_params):
    """护栏：波形峰值 ≤ 0.95（防 AUD_CLIPPING，clip_ratio 必为 0）。"""
    x = synth_fn(task, calib_params)
    assert float(np.max(np.abs(x))) <= _PEAK_GUARD


def test_synth_rms_in_calibration_band(task, calib_params):
    """判据 3：RMS 在标定值 ±10% 区间。"""
    x = synth_fn(task, calib_params)
    rms = float(np.sqrt(np.mean(x ** 2)))
    ref = calib_params.overall_rms
    assert abs(rms - ref) / ref <= 0.10, f"RMS {rms:.4f} vs 标定 {ref:.4f}"


def test_synth_crest_in_calibration_band(task, calib_params):
    """判据 3：crest 在标定值 ±10% 区间（实测 10.3-11.1）。"""
    x = synth_fn(task, calib_params)
    rms = float(np.sqrt(np.mean(x ** 2)))
    crest = float(np.max(np.abs(x))) / rms
    assert _CREST_LO <= crest <= _CREST_HI, f"crest {crest:.2f}"
