"""blade_crack calibrate：从真实开裂声纹提取合成参数（实测标定值路径）。"""
import numpy as np
import pytest

from blade_crack.calibrate import calibrate, read_wav_mono
from blade_crack.features import verify_freq
from tests.blade_crack.conftest import (DUR_S, FS, IMPACT_HZ, RESONANCE_HZ,
                                        _impact_wav_samples)


def test_calibrate_extracts_known_params(calib_wav):
    """已知参数标定 WAV：冲击重复率/共振/背景统计提取正确。"""
    calib = calibrate(calib_wav, FS)
    assert verify_freq(calib.impact_rate_hz, IMPACT_HZ), calib.impact_rate_hz
    assert verify_freq(calib.resonance_hz, RESONANCE_HZ), calib.resonance_hz
    # 背景 std 与注入 σ=0.02 同量级（低能量段统计）
    assert 0.01 < calib.background_sigma < 0.03, calib.background_sigma
    # 白噪声背景 → 谱包络近似平坦
    assert float(np.std(calib.background_shape)) < 0.3
    # 总 RMS 与直接重算一致
    expected = float(np.sqrt(np.mean(_impact_wav_samples(FS, DUR_S) ** 2)))
    assert calib.overall_rms == pytest.approx(expected, rel=0.05)
    assert len(calib.reference) == FS * DUR_S


def test_read_wav_mono_normalizes_pcm16(calib_wav):
    x, sr = read_wav_mono(calib_wav)
    assert sr == FS
    assert len(x) == FS * DUR_S
    assert float(np.max(np.abs(x))) <= 1.0
