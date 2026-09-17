"""blade_ice calibrate：谐波族提取（频谱前 N 峰）+ 背景统计。"""
import numpy as np
import pytest

from blade_ice.calibrate import calibrate
from blade_ice.features import verify_freq
from tests.blade_ice.conftest import (DUR_S, FS, HARMONICS_HZ,
                                      _harmonic_wav_samples)


def test_calibrate_extracts_harmonics(calib_wav):
    calib = calibrate(calib_wav, FS)
    assert len(calib.feature_harmonics) >= 1
    assert verify_freq(calib.feature_harmonics[0], HARMONICS_HZ[0]), \
        calib.feature_harmonics


def test_calibrate_background_and_rms(calib_wav):
    calib = calibrate(calib_wav, FS)
    assert 0.02 < calib.background_sigma < 0.10
    expected = float(np.sqrt(np.mean(_harmonic_wav_samples(FS, DUR_S) ** 2)))
    assert calib.overall_rms == pytest.approx(expected, rel=0.05)
    assert len(calib.reference) == FS * DUR_S
