"""EC 族（电气与控制信号异常）：模型、签名与签名闸的正反用例。

锚点全部来自两条实测首记录，不来自教科书：
  GEN-EC-001（fs=2560，1744.23 rpm）：dominance_1x=0.377 / kurt=2.95 / dc≈0
  MBR-EC-002（fs=12800，停机）      ：dc_ratio=3.49 / dominance≈0 / kurt=2.92
"""
import numpy as np

from synthm.gates import PhysicsSpec, gate_g2_ec_signature
from synthm.models.electrical import (apply_comm_hold, dominance_to_gain,
                                      ec_signature, severity_params,
                                      synth_ec_waveform)

FS = 2560.0
F_ROT = 1744.23 / 60.0
N = 1 << 17


def _tone(dominance, seed=42, harmonics=3, beat_hz=0.0, beat_index=0.0):
    """按生成链的口径造一条「谐波载波 + 高斯底噪」的波形。"""
    rng = np.random.RandomState(seed + 1)
    noise = rng.normal(0.0, 0.01, N)
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    unit = synth_ec_waveform(subtype="electrical", f_rot_hz=F_ROT, fs=FS,
                             n_samples=N, seed=seed, dominance=dominance,
                             harmonics=harmonics, beat_hz=beat_hz,
                             beat_index=beat_index)
    # 单位 RMS 的 1× 系数（与 synthesize._ec_c1 同口径）
    from synthm.models.electrical import _HARMONIC_WEIGHTS
    w = _HARMONIC_WEIGHTS[:harmonics]
    c1 = w[0] / float(np.sqrt(sum(c * c for c in w) / 2.0))
    gain = dominance_to_gain(dominance, c1)
    return unit * (noise_rms * gain) + noise


# ------------------------------------------------------------------ 严重度标尺
def test_severity_axes_are_disjoint_by_subtype():
    """电气型只走 dominance 轴，开关型只走 bias 轴——两个标尺不混用。"""
    assert severity_params("severe", "electrical") == (0.377, 0.0)
    assert severity_params("severe", "switch") == (0.0, 3.49)
    assert severity_params("healthy", "electrical") == (0.02, 0.0)
    # 单调性：档位越高，1× 主导度越大
    doms = [severity_params(b, "electrical")[0]
            for b in ("healthy", "light", "moderate", "severe")]
    assert doms == sorted(doms)


# ------------------------------------------------------------------ 主导度反解
def test_dominance_roundtrip_matches_declared():
    """一个声明、一次生成、一次量测：deviation 应远小于闸门 35% 容差。"""
    for target in (0.13, 0.25, 0.377):
        x = _tone(target, beat_hz=2.50, beat_index=0.45)
        got = ec_signature(x, FS, F_ROT)["dominance_1x"]
        assert abs(got - target) / target < 0.20, (target, got)


def test_dominance_saturates_below_c1():
    """d ≥ c1 不可实现（那是纯正弦），gain 必须有界而不是除零。"""
    from synthm.models.electrical import _HARMONIC_WEIGHTS
    w = _HARMONIC_WEIGHTS[:3]
    c1 = w[0] / float(np.sqrt(sum(c * c for c in w) / 2.0))
    g = dominance_to_gain(9.9, c1)
    assert np.isfinite(g) and g > 0.0


# ------------------------------------------------------------------ 开关型 / 保持型
def test_switch_subtype_has_no_carrier():
    x = synth_ec_waveform(subtype="switch", f_rot_hz=0.0, fs=FS, n_samples=1024,
                          seed=1, dominance=0.0)
    assert float(np.max(np.abs(x))) == 0.0


def test_comm_hold_freezes_segments():
    """零阶保持：被冻结片段的方差为 0，整条波形仍保留阶跃。"""
    x = np.sin(2.0 * np.pi * 29.0 * np.arange(4096) / FS)
    y = apply_comm_hold(x, FS, seed=7, hold_frac=0.5, n_segments=4)
    seg = np.array_split(y, 4)
    frozen = [s for s in seg if float(np.ptp(s)) == 0.0]
    assert len(frozen) == 2
    assert float(np.ptp(y)) > 0.0


# ------------------------------------------------------------------ 签名
def test_signature_reads_dc_offset():
    """停机态：直流偏置 3.49σ，转频主导度为 0。"""
    rng = np.random.RandomState(3)
    x = rng.normal(0.0, 0.01, N) + 3.49 * 0.01
    sig = ec_signature(x, 12800.0, 0.0)
    assert abs(sig["dc_ratio"] - 3.49) < 0.05
    assert sig["kurt"] < 4.0
    assert sig["dominance_1x"] == 0.0


# ------------------------------------------------------------------ G2E 闸门
def _spec(subtype, dominance=None, bias=0.0):
    return PhysicsSpec(fs_hz=FS, shaft_rpm=F_ROT * 60.0,
                       algorithm="ec_electrical_control", ec_subtype=subtype,
                       dominance_1x=dominance, bias_ratio=bias,
                       fault_hz=F_ROT)


def test_g2e_passes_electrical_tone():
    g = gate_g2_ec_signature({0: _tone(0.377, beat_hz=2.50, beat_index=0.45)},
                             {0: FS}, _spec("electrical", 0.377))
    assert g.passed
    assert not g.warned


def test_g2e_blocks_impulsive_signal():
    """EC 不得出现冲击：峭度 100+ 的波形必须被 block（否则下游会当成 BD）。"""
    x = np.zeros(N)
    x[::4096] = 1.0
    x += np.random.default_rng(5).normal(0.0, 1e-3, N)
    g = gate_g2_ec_signature({0: x}, {0: FS}, _spec("electrical", 0.377))
    assert not g.passed
    assert "G2E_KURT[0]" in [i.code for i in g.blocked]


def test_g2e_warns_when_switch_has_carrier():
    """开关型声明了却出现转频载波 → warn（打分不拒绝）。"""
    g = gate_g2_ec_signature({0: _tone(0.6, beat_hz=0.0)}, {0: FS},
                             _spec("switch", None, 0.0))
    assert g.passed          # warn 不阻断
    assert "G2E_DOMINANCE_1X[0]" in [i.code for i in g.warned]
