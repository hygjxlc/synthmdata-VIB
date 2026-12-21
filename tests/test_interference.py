"""P2/G2：干扰层生成、频带工具、反演三档、真实数据反演。"""
import inspect
from pathlib import Path

import numpy as np
import pytest

from synthm.interference import (InterferenceComponent, InterferenceSpec,
                                 band_energy_ratio, band_rms, infer,
                                 infer_case, render, rescale_to_ratio)

ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = ROOT / "data" / "hn_vib_13cases" / "ZD-WP-RM-FL-GBX-VX-003"
REAL_0003 = CASE_DIR / "ZD-WP-RM-FL-GBX-VX-003-VIB-0003.json"
REAL_0005 = CASE_DIR / "ZD-WP-RM-FL-GBX-VX-003-VIB-0005.json"

FS_LOW = 244.140625          # 低频通道，df = 0.00745 Hz，可分辨 0.017 Hz 多峰
N = 32768


def _sine_plus_noise(f0=100.02, amp=0.05, sigma=0.02, fs=FS_LOW, seed=0):
    g = np.random.default_rng(seed)
    t = np.arange(N) / fs
    return amp * np.cos(2 * np.pi * f0 * t) + g.normal(0.0, sigma, N)


# ---------------------------------------------------------------- 接口约束
def test_render_has_no_speed_parameter():
    """转速解耦必须是接口级的：签名里不能出现任何转速/阶次参数。"""
    names = set(inspect.signature(render).parameters)
    forbidden = {"rpm", "fr", "speed", "speed_profile", "order", "orders",
                 "shaft_hz", "rotational_hz"}
    assert not (names & forbidden), names & forbidden


def test_render_disabled_returns_zeros():
    t = np.arange(N) / FS_LOW
    out = render(InterferenceSpec(enabled=False), t, FS_LOW)
    assert out.shape == (N,) and not out.any()


def test_render_amplitude_rms():
    """amplitude_rms 是 RMS 语义，不是峰值。"""
    spec = InterferenceSpec(enabled=True, components=[
        InterferenceComponent(center_hz=100.0, bandwidth_hz=0.2,
                              amplitude_rms=0.05, phase_walk_hz=0.0)])
    t = np.arange(N) / FS_LOW
    y = render(spec, t, FS_LOW)
    assert abs(float(np.sqrt(np.mean(y ** 2))) - 0.05) / 0.05 < 0.01


def test_render_phase_walk_broadens():
    """相位游走让谱线展宽，纯相干正弦不会。"""
    t = np.arange(N) / FS_LOW
    base = InterferenceComponent(center_hz=100.0, amplitude_rms=0.05,
                                 phase_walk_hz=0.0)
    walk = InterferenceComponent(center_hz=100.0, amplitude_rms=0.05,
                                 phase_walk_hz=0.5)
    r0 = band_energy_ratio(render(InterferenceSpec(enabled=True,
                                                   components=[base]),
                                  t, FS_LOW), FS_LOW, 99.9, 100.1)
    r1 = band_energy_ratio(render(InterferenceSpec(enabled=True,
                                                   components=[walk]),
                                  t, FS_LOW, rng=np.random.default_rng(1)),
                           FS_LOW, 99.9, 100.1)
    assert r1 < r0, (r0, r1)


def test_total_rms_quadrature():
    spec = InterferenceSpec(enabled=True, components=[
        InterferenceComponent(center_hz=100.0, amplitude_rms=0.03),
        InterferenceComponent(center_hz=200.0, amplitude_rms=0.04)])
    assert abs(spec.total_rms() - 0.05) < 1e-12


# ---------------------------------------------------------------- 频带工具
def test_band_rms_sine_exact():
    """纯正弦 A·cos 的带内 RMS = A/√2（Parseval 口径的直检）。"""
    t = np.arange(N) / FS_LOW
    x = 0.15 * np.cos(2 * np.pi * 100.0 * t)
    val = band_rms(x, FS_LOW, 99.0, 101.0)
    assert abs(val - 0.15 / np.sqrt(2)) / (0.15 / np.sqrt(2)) < 0.01


def test_band_rms_narrow_band_not_zero():
    """±0.007 Hz 的极窄带：butter 会返回 0，频域积分必须给出真值。"""
    t = np.arange(N) / FS_LOW
    x = 0.15 * np.cos(2 * np.pi * 100.0 * t)
    val = band_rms(x, FS_LOW, 99.996, 100.004)
    assert val > 0.05, val


def test_band_energy_ratio_bounds():
    x = _sine_plus_noise()
    r = band_energy_ratio(x, FS_LOW, 92.0, 108.0)
    assert 0.0 <= r <= 1.0
    assert r > 0.5                       # 正弦占主导
    assert band_energy_ratio(x, FS_LOW, 92.0, 108.0) == \
        pytest.approx(band_energy_ratio(x, FS_LOW, 92.0, 108.0))


# ---------------------------------------------------------------- 反演三档
def test_infer_white_noise_disabled():
    """白噪声在 64–110 Hz 也占 30%+ 能量，必须靠峰/中位比排除。"""
    x = np.random.default_rng(7).normal(0.0, 0.05, N)
    assert not infer(x, FS_LOW).enabled


def test_infer_sine_enabled_and_centered():
    spec = infer(_sine_plus_noise(f0=100.02), FS_LOW)
    assert spec.enabled and spec.components
    best = max(spec.components, key=lambda c: c.amplitude_rms)
    assert abs(best.center_hz - 100.02) < 0.05, best.center_hz
    assert abs(best.amplitude_rms - 0.05) / 0.05 < 0.35, best.amplitude_rms


def test_infer_multiplet_resolved():
    """0.03 Hz 间隔的多峰在 df=0.00745 下应被分解，而不是并成一个。"""
    g = np.random.default_rng(11)
    t = np.arange(N) / FS_LOW
    x = (0.04 * np.cos(2 * np.pi * 100.00 * t + 0.1)
         + 0.04 * np.cos(2 * np.pi * 100.03 * t + 1.0)
         + g.normal(0.0, 0.01, N))
    spec = infer(x, FS_LOW, prominence_rel=0.02)
    assert spec.enabled and len(spec.components) >= 2, spec.describe()


def test_infer_low_resolution_degenerates():
    """fs=24414 时 df=0.745 Hz，无法分解 ±0.1 Hz 结构，只能给单宽带分量。"""
    fs = 24414.0625
    t = np.arange(N) / fs
    x = 0.05 * np.cos(2 * np.pi * 100.0 * t) + \
        np.random.default_rng(3).normal(0.0, 0.02, N)
    spec = infer(x, fs)
    assert spec.enabled and len(spec.components) == 1, spec.describe()
    c = spec.components[0]
    assert c.center_hz == pytest.approx(100.0)
    assert c.bandwidth_hz >= 4.0 * fs / N


def test_infer_short_record_disabled():
    assert not infer(np.zeros(100), FS_LOW).enabled


def test_rescale_to_ratio():
    x = _sine_plus_noise()
    spec = infer(x, FS_LOW)
    cur = band_energy_ratio(x, FS_LOW, 64.0, 110.0)
    out = rescale_to_ratio(spec, x, FS_LOW, 64.0, 110.0, 2.0 * cur)
    k = out.components[0].amplitude_rms / spec.components[0].amplitude_rms
    assert k == pytest.approx(np.sqrt(2.0), rel=1e-9)


def test_rescale_noop_when_disabled():
    spec = InterferenceSpec(enabled=False)
    assert rescale_to_ratio(spec, np.zeros(16), FS_LOW, 64, 110, 0.5) is spec


# ---------------------------------------------------------------- 真实数据
@pytest.fixture(scope="module")
def real_calibs():
    if not (REAL_0003.exists() and REAL_0005.exists()):
        pytest.skip("华能真实数据未就位")
    from synthm.vib_source import calibrate_snapshot
    return {t: calibrate_snapshot(p) for t, p in
            (("0003", REAL_0003), ("0005", REAL_0005))}


def test_real_low_freq_channels_enabled(real_calibs):
    """131/135/137/141 有实测 100 Hz 干扰，中心应落在 99–101 Hz。"""
    c = real_calibs["0005"]
    for pid in (131, 135, 137, 141):
        spec = infer(c.waveforms[pid], c.fs_map[pid])
        assert spec.enabled, pid
        best = max(spec.components, key=lambda x: x.amplitude_rms)
        assert 99.0 < best.center_hz < 101.0, (pid, best.center_hz)


def test_real_ratio_varies_by_channel_and_file(real_calibs):
    """干扰占比不是常数：0005-141 高、0005-131 低、同通道 0003-141 更低。"""
    r = {t: {pid: band_energy_ratio(c.waveforms[pid], c.fs_map[pid], 64, 110)
             for pid in (131, 135, 137, 141)}
         for t, c in real_calibs.items()}
    assert r["0005"][141] > 0.5, r["0005"]
    assert r["0005"][131] < 0.1, r["0005"]
    assert r["0003"][141] < 0.1, r["0003"]
    assert r["0005"][141] - r["0005"][131] > 0.5


def test_real_infer_case_reports_usable(real_calibs):
    c = real_calibs["0005"]
    case = infer_case(c.waveforms, c.fs_map)
    assert set(case.usable) >= {131, 135, 137, 141}, case.usable
    d = case.to_dict()
    assert len(d["channels"]) == len(c.waveforms)
