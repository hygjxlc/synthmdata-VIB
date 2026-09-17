"""blade_ice synthesize：谐波族/BPF 锚点 + 护栏 + 帧能量起伏（SNR 口径）+ 统计区间。"""
import numpy as np

from blade_ice.features import spectrum_peak, verify_freq
from blade_ice.synthesize import synth_fn

_PEAK_GUARD = 0.95
_CREST_LO, _CREST_HI = 1.35, 1.65   # 标定 crest 1.5 ±10%
_SNR_MIN_DB = 10.0                  # noisecheck AUD 闸门阈值（设计目标 11-13）


def _frame_energy(x: np.ndarray, frame: int = 1024) -> np.ndarray:
    """noisecheck algorithms.windowed_rms 同构（窗 RMS，步=窗/2）。"""
    step = max(1, frame // 2)
    return np.array([float(np.sqrt(np.mean(x[s:s + frame] ** 2)))
                     for s in range(0, len(x), step)])


def _snr_db(x: np.ndarray) -> float:
    """noisecheck algorithms.estimate_snr 同构：10log10(q90/q10)。"""
    e = _frame_energy(x)
    q10 = float(np.quantile(e, 0.1))
    q90 = float(np.quantile(e, 0.9))
    return float(10 * np.log10(max(q90, q10) / q10))


def test_synth_primary_harmonic(task, calib_params):
    """判据 2：主谐波谱峰命中标定 172.3Hz ±0.5%。"""
    x = synth_fn(task, calib_params)
    peak = spectrum_peak(x, 44100.0, (100.0, 250.0))
    assert verify_freq(peak, calib_params.feature_harmonics[0]), \
        f"主谐波谱峰 {peak:.2f}Hz vs 标定 {calib_params.feature_harmonics[0]:.1f}Hz"


def test_synth_bpf_anchor(task, calib_params):
    """判据 2 合成侧 BPF：低频段谱峰命中 1.3Hz。"""
    x = synth_fn(task, calib_params)
    peak = spectrum_peak(x, 44100.0, (0.5, 5.0))
    assert verify_freq(peak, 1.3), f"BPF 谱峰 {peak:.3f}Hz"


def test_synth_peak_guard(task, calib_params):
    """护栏：限幅后峰值 ≤ 0.95（clip_ratio=0 前提）。"""
    x = synth_fn(task, calib_params)
    assert float(np.max(np.abs(x))) <= _PEAK_GUARD


def test_synth_frame_snr_above_gate(task, calib_params):
    """判据 4 前置防线：noisecheck SNR 口径（帧 RMS 分位比）≥ 闸门 10dB。"""
    x = synth_fn(task, calib_params)
    snr = _snr_db(x)
    assert snr >= _SNR_MIN_DB, f"帧能量分位比 SNR {snr:.1f}dB < 10dB"


def test_synth_rms_in_calibration_band(task, calib_params):
    """判据 3：RMS 在标定值 ±10% 区间（限幅削尾 ≈2-4% 偏差）。"""
    x = synth_fn(task, calib_params)
    rms = float(np.sqrt(np.mean(x ** 2)))
    ref = calib_params.overall_rms
    assert abs(rms - ref) / ref <= 0.10, f"RMS {rms:.4f} vs 标定 {ref:.4f}"


def test_synth_crest_in_calibration_band(task, calib_params):
    """判据 3：crest 在标定值 ±10% 区间（限幅压 crest ≈1.41-1.45）。"""
    x = synth_fn(task, calib_params)
    rms = float(np.sqrt(np.mean(x ** 2)))
    crest = float(np.max(np.abs(x))) / rms
    assert _CREST_LO <= crest <= _CREST_HI, f"crest {crest:.2f}"
