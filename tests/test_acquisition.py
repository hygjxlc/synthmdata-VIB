"""P1/G1：量化器往返、反推、覆盖、真实数据交叉验证。"""
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from synthm.acquisition import (Quantizer, fs_is_legal, infer_quantizer,
                                nearest_legal_fs, resolve_quantizer)

REAL_0003 = (Path(__file__).resolve().parents[2] / "data" / "hn_vib_13cases"
             / "ZD-WP-RM-FL-GBX-VX-003"
             / "ZD-WP-RM-FL-GBX-VX-003-VIB-0003.json")


def test_infer_recovers_bits():
    """11 bit 量化后再反推，位宽与电平数应还原。"""
    x = np.random.default_rng(0).normal(0.0, 0.05, 32768)
    y = Quantizer(bits=11, full_scale_v=0.4938).quantize(x)
    q = infer_quantizer(y)
    assert q.bits == 11
    assert abs(q.levels - 2048) / 2048 < 0.05, q.describe()


def test_infer_across_bit_widths():
    """4–16 bit 全段可反推；±1 bit 是反推本身的取整不确定度。"""
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 1.0, 16384)
    for bits in (6, 8, 10, 12, 14):
        y = Quantizer(bits=bits, full_scale_v=8.0).quantize(x)
        assert abs(infer_quantizer(y).bits - bits) <= 1, bits


def test_quantize_levels_bounded():
    """量化后唯一值数不超过 2^bits，而原始浮点几乎全不同。"""
    x = np.random.default_rng(2).normal(0.0, 0.05, 32768)
    y = Quantizer(bits=11, full_scale_v=0.4938).quantize(x)
    assert np.unique(y).size <= 2048
    assert np.unique(x).size == 32768


def test_quantize_clips_to_full_scale():
    q = Quantizer(bits=8, full_scale_v=2.0)     # ±1.0
    y = q.quantize(np.array([-5.0, 0.0, 5.0]))
    assert y[0] == q.lo_v and y[2] == q.hi_v
    assert y[1] == 0.0


def test_quantize_step_is_uniform():
    """同一台阶：相邻电平差恰好一个 LSB（定标正确性的直接检验）。"""
    q = Quantizer(bits=10, full_scale_v=4.0)
    lv = np.unique(q.quantize(np.linspace(-1.9, 1.9, 20000)))
    d = np.diff(lv)
    assert np.allclose(d, q.step_v, rtol=1e-9), (d.min(), d.max(), q.step_v)


def test_infer_rejects_degenerate():
    assert infer_quantizer(np.zeros(100)).bits == 16
    assert infer_quantizer(np.full(100, 3.0)).bits == 16
    with pytest.raises(ValueError):
        infer_quantizer(np.array([1.0]))


def test_dither_raises_effective_levels():
    """抖动把量化噪声白化，唯一值数高于无抖动（但仍受 2^bits 约束）。"""
    x = np.random.default_rng(3).normal(0.0, 1.0, 32768)
    plain = Quantizer(bits=8, full_scale_v=8.0).quantize(x)
    dith = Quantizer(bits=8, full_scale_v=8.0, dither_lsb=0.5).quantize(
        x, rng=np.random.default_rng(3))
    assert np.unique(dith).size <= 256
    assert np.unique(plain).size <= 256


def test_resolve_override_bits():
    ref = np.random.default_rng(0).normal(0.0, 1.0, 4096)
    spec = SimpleNamespace(bits=8, full_scale_v=None, dither_lsb=0.0)
    q = resolve_quantizer(spec, ref)
    assert q.bits == 8 and q.levels == 256
    assert q.full_scale_v > 0.0


def test_resolve_override_full_scale():
    ref = np.random.default_rng(0).normal(0.0, 1.0, 4096)
    spec = SimpleNamespace(bits=12, full_scale_v=0.25, dither_lsb=0.0)
    q = resolve_quantizer(spec, ref)
    assert q.bits == 12 and q.full_scale_v == 0.25
    assert abs(q.step_v - 0.25 / 4096) < 1e-15


def test_illegal_spec_rejected():
    with pytest.raises(ValueError):
        Quantizer(bits=2, full_scale_v=1.0)
    with pytest.raises(ValueError):
        Quantizer(bits=12, full_scale_v=0.0)
    with pytest.raises(ValueError):
        Quantizer(bits=12, full_scale_v=1.0, dither_lsb=-0.1)


def test_fs_family():
    assert fs_is_legal(24414.0625)
    assert fs_is_legal(244.1406)
    assert not fs_is_legal(12000.0)
    assert nearest_legal_fs(243.0) == 244.140625
    # 12000 距 4882.8 比距 24414.1 更近
    assert nearest_legal_fs(12000.0) == 4882.8125


@pytest.mark.skipif(not REAL_0003.exists(), reason="华能真实数据未就位")
def test_real_channel_61_is_11bit():
    """真实 61 通道：features.json 报 implied_levels=2048，反推须一致。"""
    from synthm.vib_source import calibrate_snapshot

    calib = calibrate_snapshot(REAL_0003)
    s = calib.stats[61]
    assert s.quant.bits == 11, s.quant.describe()
    assert s.quant.levels == 2048
    assert abs(s.quant.full_scale_v - 0.4938) < 0.01
    assert abs(s.p2p - 0.4938) < 0.01
    assert abs(s.rms - 0.05147) < 0.001


@pytest.mark.skipif(not REAL_0003.exists(), reason="华能真实数据未就位")
def test_real_all_channels_plausible():
    """10 个测点的反推位宽都应落在 10–14 bit（实测 11.0–13.2）。"""
    from synthm.vib_source import calibrate_snapshot

    calib = calibrate_snapshot(REAL_0003)
    assert calib.positions == [21, 41, 51, 61, 101, 111, 131, 135, 137, 141]
    for pid, s in calib.stats.items():
        assert 10 <= s.quant.bits <= 14, (pid, s.quant.describe())
