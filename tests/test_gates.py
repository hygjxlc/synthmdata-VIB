"""P1/P2：G0–G4 闸门的正反用例与误报边界。"""
import numpy as np

from synthm.acquisition import Quantizer
from synthm.gates import (PhysicsSpec, gate_g0_structure, gate_g1_acquisition,
                          gate_g2_selfconsistent, gate_g3_channel_stats,
                          gate_g4_cross_channel, run_gates, summarize)
from synthm.vib_source import ChannelBaseline

FS_HN = 24414.0625
FS_CWRU = 12000.0


def _white(n=8192, sd=0.1, seed=0):
    return np.random.default_rng(seed).normal(0.0, sd, n)


# ------------------------------------------------------------------ G0
def test_g0_passes_clean_signal():
    g = gate_g0_structure({61: _white(32768)}, {61: FS_HN}, n_points=32768)
    assert g.passed
    assert not g.blocked


def test_g0_blocks_nan():
    x = _white(1024)
    x[7] = np.nan
    g = gate_g0_structure({61: x}, {61: FS_HN})
    assert not g.passed
    assert "G0_NONFINITE[61]" in [i.code for i in g.blocked]


def test_g0_blocks_zero_and_short():
    g = gate_g0_structure({61: np.zeros(1024)}, {61: FS_HN})
    assert "G0_ZERO[61]" in [i.code for i in g.blocked]
    g2 = gate_g0_structure({61: _white(16)}, {61: FS_HN})
    assert "G0_TOO_SHORT[61]" in [i.code for i in g2.blocked]


def test_g0_blocks_length_mismatch():
    g = gate_g0_structure({61: _white(4096)}, {61: FS_HN}, n_points=32768)
    assert "G0_LENGTH" in [i.code for i in g.blocked]
    g2 = gate_g0_structure({61: _white(1024), 111: _white(2048)},
                           {61: FS_HN, 111: FS_HN})
    assert "G0_LENGTH_MIXED" in [i.code for i in g2.blocked]


def test_g0_fs_family_is_warn_not_block():
    """CWRU 的 12 kHz 不在华能四档内，是口径差异，不能阻断。"""
    g = gate_g0_structure({0: _white(1024)}, {0: FS_CWRU})
    assert g.passed
    fam = [i for i in g.items if i.code == "G0_FS_FAMILY"]
    assert fam and not fam[0].passed


def test_g0_blocks_illegal_fs():
    g = gate_g0_structure({0: _white(1024)}, {0: -1.0})
    assert not g.passed


def test_g0_ts_mixed():
    g = gate_g0_structure({61: _white(1024)}, {61: FS_HN},
                          ts_set={"a", "b"})
    assert "G0_TS_MIXED" in [i.code for i in g.blocked]


# ------------------------------------------------------------------ G1
def test_g1_flags_unquantized_float():
    """连续浮点（电平数 ≈ 样本数）必须 block——真实 ADC 不可能这样。"""
    g = gate_g1_acquisition({0: _white(32768)}, {0: Quantizer(11, 6.0)})
    assert not g.passed
    assert any(c.startswith("G1_NOT_QUANTIZED") for c in
               [i.code for i in g.blocked])


def test_g1_accepts_matching_quantizer():
    q = Quantizer(bits=11, full_scale_v=6.0)
    x = q.quantize(_white(32768, sd=1.0))
    g = gate_g1_acquisition({0: x}, {0: q})
    assert g.passed, [i.to_dict() for i in g.blocked]


def test_g1_blocks_wrong_bit_width():
    x = Quantizer(bits=8, full_scale_v=6.0).quantize(_white(32768, sd=1.0))
    g = gate_g1_acquisition({0: x}, {0: Quantizer(13, 6.0)})
    assert not g.passed
    assert "G1_BITS[0]" in [i.code for i in g.blocked]


def test_g1_detects_clipping():
    q = Quantizer(bits=8, full_scale_v=1.0)      # ±0.5
    x = q.quantize(_white(4096, sd=5.0))         # 远超满量程
    g = gate_g1_acquisition({0: x}, {0: q})
    assert "G1_CLIP[0]" in [i.code for i in g.blocked]


# ------------------------------------------------------------------ G2
def test_g2_cwru_bearing_identities_hold():
    ps = PhysicsSpec(fs_hz=FS_CWRU, shaft_rpm=1797.0,
                     bearing={"n_balls": 9, "ball_d": 7.94,
                              "pitch_d": 39.04, "contact_angle": 0.0},
                     max_freq_hz=4000.0)
    g = gate_g2_selfconsistent(ps)
    assert g.passed, [i.to_dict() for i in g.blocked]


def test_g2_blocks_nyquist_violation():
    """低频通道（fs=244）不能声称要覆盖 9.6 kHz 载波。"""
    ps = PhysicsSpec(fs_hz=244.140625, max_freq_hz=9600.0)
    g = gate_g2_selfconsistent(ps)
    assert not g.passed
    assert "G2_NYQUIST" in [i.code for i in g.blocked]


def test_g2_blocks_bad_teeth():
    ps = PhysicsSpec(fs_hz=FS_HN, teeth=[0, 37.5])
    g = gate_g2_selfconsistent(ps)
    codes = [i.code for i in g.blocked]
    assert "G2_TEETH[0]" in codes and "G2_TEETH[1]" in codes


def test_g2_interference_coupling_is_warn():
    """干扰落在 1X 上只 warn：可用但口径不清。"""
    ps = PhysicsSpec(fs_hz=FS_HN, shaft_rpm=1536.4, orders={"1p": 1.0},
                     interference_hz=[25.62], max_freq_hz=9000.0)
    g = gate_g2_selfconsistent(ps)
    assert g.passed
    assert "G2_INTERFERENCE_COUPLED" in [i.code for i in g.warned]


def test_g2_from_task_duck_types():
    class _Op:
        sample_rate_hz = FS_CWRU
        shaft_rpm = 1797.0

    class _Br:
        n_balls = 9
        ball_diameter_mm = 7.94
        pitch_diameter_mm = 39.04
        contact_angle_deg = 0.0

    class _Task:
        operating = _Op()
        bearing = _Br()

    ps = PhysicsSpec.from_task(_Task())
    assert ps.fs_hz == FS_CWRU and ps.bearing["n_balls"] == 9


# ------------------------------------------------------------------ G3
def _baseline(pid, fs, **kw):
    base = dict(position_id=pid, fs_hz=fs, rms=0.05, p2p=0.49,
                kurtosis=3.0, skew=0.0, crest=5.0, neg_pos=1.3,
                implied_levels=2048, min_step=2.41e-4)
    base.update(kw)
    return ChannelBaseline(**base)


def test_g3_never_blocks():
    """G3 是打分闸：全错也不能 block 任务。"""
    waves = {61: _white(8192, sd=1.0)}
    g = gate_g3_channel_stats(waves, {61: FS_HN}, {61: _baseline(61, FS_HN)})
    assert g.passed
    assert g.warned


def test_g3_matching_stats_pass():
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 0.05, 8192)
    b = _baseline(61, FS_HN, rms=float(np.sqrt(np.mean(x ** 2))),
                  p2p=float(x.max() - x.min()),
                  kurtosis=float(np.mean((x / x.std()) ** 4)))
    g = gate_g3_channel_stats({61: x}, {61: FS_HN}, {61: b})
    assert not g.warned, [i.to_dict() for i in g.warned]


def test_g3_skips_without_baseline():
    g = gate_g3_channel_stats({61: _white(1024)}, {61: FS_HN}, {})
    assert g.passed and g.items and g.items[0].code == "G3_SKIPPED"


# ------------------------------------------------------------------ G4
def test_g4_flags_independent_noise():
    """三个通道各自独立白噪声 → 无共享谱峰。"""
    waves = {pid: _white(8192, seed=pid)
             for pid in (21, 41, 51)}
    g = gate_g4_cross_channel(waves, {p: 2441.40625 for p in waves})
    codes = [i.code for i in g.warned]
    assert "G4_SHARED_PEAK" in codes


def test_g4_detects_shared_source():
    """三个通道共用一个 935 Hz 源 → 共享峰成立（对应线索 2）。"""
    fs = 2441.40625
    n = 8192
    t = np.arange(n) / fs
    waves = {}
    for i, pid in enumerate((21, 41, 51)):
        waves[pid] = (0.30 * np.sin(2 * np.pi * 935.0 * t)
                      + 0.05 * np.random.default_rng(i).normal(0, 1, n))
    g = gate_g4_cross_channel(waves, {p: fs for p in waves})
    shared = [i for i in g.items if i.code == "G4_SHARED_PEAK"]
    assert shared and shared[0].passed


def test_g4_flags_identical_channels():
    """10 个通道完全一样 → 缺传递函数差异，应 warn。"""
    x = _white(8192)
    waves = {pid: x.copy() for pid in range(10)}
    g = gate_g4_cross_channel(waves, {p: 2441.40625 for p in waves})
    assert "G4_GRID_SPREAD" in [i.code for i in g.warned]


def test_g4_single_channel_skips():
    g = gate_g4_cross_channel({61: _white(1024)}, {61: FS_HN})
    assert g.passed and g.items[0].code == "G4_SKIPPED"


# ------------------------------------------------------------------ 编排
def test_run_gates_skips_missing_inputs():
    results = run_gates(waves={0: _white(1024)}, fs_map={0: FS_CWRU})
    names = [r.gate for r in results]
    assert names == ["g0_structure", "g1_acquisition"]
    assert all(r.passed for r in results)


def test_summarize_shape():
    results = run_gates(waves={0: _white(1024)}, fs_map={0: FS_CWRU})
    s = summarize(results)
    assert s["passed"] is True
    assert s["blocked_codes"] == []
    assert set(s["gates"]) == {"g0_structure", "g1_acquisition"}
