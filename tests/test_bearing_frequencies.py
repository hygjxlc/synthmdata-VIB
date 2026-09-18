"""特征频率公式：CWRU 6205 理论值对照（1797rpm）。"""
import pytest

from synthm.models.bearing import characteristic_frequencies

CW = dict(n_balls=9, ball_diameter_mm=7.94, pitch_diameter_mm=39.04,
          contact_angle_deg=0.0, shaft_rpm=1797)


def test_cwru_6205_theoretical_values():
    f = characteristic_frequencies(**CW)
    assert f["bpfo"] == pytest.approx(107.36, abs=0.1)
    assert f["bpfi"] == pytest.approx(162.19, abs=0.1)
    assert f["bsf"] == pytest.approx(70.59, abs=0.1)   # 滚珠自转频率
    assert f["ftf"] == pytest.approx(11.93, abs=0.1)


def test_ball_defect_impact_rate_is_2x_bsf():
    f = characteristic_frequencies(**CW)
    assert 2.0 * f["bsf"] == pytest.approx(141.17, abs=0.1)  # CWRU 表值


def test_rpm_scaling_is_linear():
    f1 = characteristic_frequencies(**CW)
    f2 = characteristic_frequencies(**{**CW, "shaft_rpm": 3594})
    assert f2["bpfo"] == pytest.approx(2.0 * f1["bpfo"], abs=0.2)
