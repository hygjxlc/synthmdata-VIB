"""生成：同 seed 复现 / 包络谱峰值命中理论 BPFO（±0.5%）。"""
import numpy as np

from synthm.calibrate import CalibParams
from synthm.synthesize import (envelope_spectrum_peak, synth_fn,
                               verify_envelope_peak)
from synthm.task import TaskConfig


def _task(duration_s=5.0, jitter_pct=0.0) -> TaskConfig:
    return TaskConfig.model_validate({
        "task_id": "SYN-VIB-20260916-001",
        "config_ver": "Switch10-CFG-2026-09-16",
        "modality": "vibration",
        "bearing": {"n_balls": 9, "ball_diameter_mm": 7.94,
                    "pitch_diameter_mm": 39.04, "contact_angle_deg": 0.0},
        "fault": {"location": "outer_race", "severity_mm": 0.18},
        "operating": {"shaft_rpm": 1797, "sample_rate_hz": 12000,
                      "duration_s": duration_s},
        "calibration": {"source": "x.parquet", "fdl": "x.yaml"},
        "synthesis": {"seed": 42, "jitter_pct": jitter_pct, "snr_db": 30,
                      "harmonics": 3},
        "posterior": {"interpreter": "p", "cli": "c"},
        "output": {"root": "synthetic"},
    })


def _calib() -> CalibParams:
    return CalibParams(3000.0, 1e-4, (-1.0, 1.0), 1.0, np.zeros(100))


def test_synth_seed_reproducible():
    t = _task()
    a = synth_fn(t, _calib())
    b = synth_fn(t, _calib())
    assert a.tobytes() == b.tobytes()


def test_envelope_peak_matches_bpfo():
    """验收标准 1：包络谱峰值与理论 BPFO=107.36Hz 偏差 ≤0.5%。"""
    t = _task(duration_s=5.0, jitter_pct=0.0)
    x = synth_fn(t, _calib())
    ok, peak = verify_envelope_peak(x, 12000.0, 107.36)
    assert ok, f"包络谱峰值 {peak:.2f}Hz 偏离理论值超容差"


def test_envelope_spectrum_peak_on_am():
    """AM 调制：包络谱峰值在调制频率 50Hz。
    注：纯正弦的 Hilbert 包络是常数，包络谱无峰，不作测试信号。"""
    fs, n = 12000, 60000
    t = np.arange(n) / fs
    x = (1.0 + 0.5 * np.cos(2 * np.pi * 50.0 * t)) * \
        np.sin(2 * np.pi * 1000.0 * t)
    assert envelope_spectrum_peak(x, fs) == 50.0
