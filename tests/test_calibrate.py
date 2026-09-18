"""标定：CWRU 真实 parquet → 共振带 / 背景统计（稳定可复现）。"""
from pathlib import Path

from synthm.calibrate import calibrate

CWRU = (Path(__file__).resolve().parents[1] /
        "sample_real_out" / "cwru_bearing_mat.parquet")


def test_calibrate_on_real_cwru():
    c = calibrate(CWRU, 12000.0)
    assert 1000.0 < c.resonance_hz < 6000.0
    assert c.background_sigma > 0.0
    assert c.amp_range[1] > c.amp_range[0]
    assert 0.1 < c.overall_rms < 0.2  # X118 DE 实测 ≈ 0.139
    assert len(c.reference) == 122571  # X118 DE 完整波形


def test_calibrate_stable_across_runs():
    c1 = calibrate(CWRU, 12000.0)
    c2 = calibrate(CWRU, 12000.0)
    assert c1.resonance_hz == c2.resonance_hz
    assert c1.background_sigma == c2.background_sigma
