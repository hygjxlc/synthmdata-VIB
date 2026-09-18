"""冲击响应波形：同 seed 字节级复现 / 冲击间隔 = 故障周期。"""
import numpy as np
import pytest
import scipy.signal

from synthm.models.bearing import synth_fault_waveform


def test_seed_reproducible_bytewise():
    a = synth_fault_waveform(107.36, 3000.0, 12000, 24000, seed=7)
    b = synth_fault_waveform(107.36, 3000.0, 12000, 24000, seed=7)
    assert a.tobytes() == b.tobytes()


def test_length_and_energy():
    x = synth_fault_waveform(107.36, 3000.0, 12000, 24000, seed=7)
    assert len(x) == 24000
    assert np.std(x) > 0.0


def test_impact_interval_matches_fault_period():
    x = synth_fault_waveform(107.36, 3000.0, 12000, 24000, seed=7,
                             jitter_pct=0.0)
    env = np.abs(scipy.signal.hilbert(x))
    # prominence 门槛：排除包络尾部涟漪（载波泄漏），只保留冲击主峰
    peaks = scipy.signal.find_peaks(env, distance=50,
                                    prominence=0.2 * env.max())[0]
    gaps = np.diff(peaks) / 12000.0  # 秒
    assert np.allclose(gaps, 1.0 / 107.36, rtol=0.02)
