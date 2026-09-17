"""blade_crack features：BPF 推导 + 谱峰工具 + 容差验证。"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from blade_crack.features import (bpf, bpf_harmonics, envelope_spectrum_peak,
                                  rotor_frequency, spectrum_peak, verify_freq)
from blade_crack.task import TaskConfig


def _task():
    return TaskConfig.model_validate({
        "task_id": "SYN-AUD-20260916-001",
        "config_ver": "v1", "modality": "audio",
        "turbine": {"blades": 3, "rotor_rpm": 26},
        "fault": {"type": "crack"},
        "operating": {"sample_rate_hz": 44100, "duration_s": 30},
        "calibration": {"source": "x.wav", "fdl": "x.yaml"},
        "synthesis": {"seed": 42},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe"},
    })


def test_bpf_vestas_v52():
    assert rotor_frequency(26) == pytest.approx(0.4333, abs=1e-4)
    assert bpf(3, 26) == pytest.approx(1.3, abs=1e-6)
    assert bpf_harmonics(_task().turbine) == \
        [pytest.approx(f) for f in (1.3, 2.6, 3.9)]


def test_spectrum_peak_interpolated():
    """30s/44.1kHz 纯音 75.4Hz：抛物线插值峰值优于 bin/10。"""
    fs, dur = 44100, 30
    t = np.arange(int(fs * dur)) / fs
    x = np.sin(2 * np.pi * 75.4 * t)
    peak = spectrum_peak(x, fs, (50.0, 200.0))
    assert abs(peak - 75.4) <= 0.01


def test_envelope_peak_impact():
    """包络谱：11.4Hz 冲击重复率检出（30s 分辨率 0.033Hz）。"""
    fs, dur = 44100, 30
    t = np.arange(int(fs * dur)) / fs
    x = np.zeros(len(t))
    period = int(fs / 11.4)
    x[::period] = 1.0
    peak = envelope_spectrum_peak(x, fs)
    assert abs(peak - 11.4) <= 0.02


def test_verify_freq_tolerance():
    assert verify_freq(75.4, 75.5)            # 0.1Hz < 0.5%×75.4=0.377
    assert not verify_freq(75.4, 76.0)        # 0.6Hz > 0.377
    assert verify_freq(1.31, 1.3)             # 0.01 < max(0.0065, 0.05)
    assert not verify_freq(1.4, 1.3)          # 0.1 > 0.05
