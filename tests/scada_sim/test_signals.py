"""scada_sim.signals：三态读数 / 导叶映射 / 波动幅度 / 过渡形态 / 量程护栏。

口径 = noisecheck csv_scada 检查语义（clean 样本须 verdict=pass）：
- 运行域无 robust z > 4.5 野值（过渡点在 RUN 段内部之外或已被 guard 排除）
- 低值域 CG 恒定（规则 4/5/8），量程护栏全通道（规则 1/2）
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scada_sim.signals import AR1_RHO, sigma_eps_of, synthesize_clean  # noqa: E402
from scada_sim.state_machine import OFF, RUN, STANDBY, segments  # noqa: E402
from scada_sim.template import get_template  # noqa: E402

TPL = get_template("oxidation_fan")
UNIT = "11"


def _synth(calib, segs, seed=42):
    """三台同构状态链 + 干净信号 X（n × 6，列序 = data_columns）。"""
    n = sum(L for _, L in segs)
    st = np.empty(n, dtype=np.int8)
    pos = 0
    for s, L in segs:
        st[pos:pos + L] = s
        pos += L
    states = {u: st.copy() for u in TPL.units}
    rng = np.random.default_rng(seed)
    X = synthesize_clean(calib, TPL, states, n, rng)
    return states, X


def test_sigma_eps_from_diff_std(calib):
    uc = calib.units[UNIT]
    assert sigma_eps_of(uc) == pytest.approx(
        uc.diff_std / np.sqrt(2.0 / (1.0 + AR1_RHO)), rel=1e-12)


def test_run_levels_and_vane_map(calib):
    states, X = _synth(calib, [(RUN, 4000), (STANDBY, 600), (OFF, 300)])
    uc = calib.units[UNIT]
    ci = TPL.channel_index(UNIT, "current")
    gi = TPL.channel_index(UNIT, "guide_vane")
    run = states[UNIT] == RUN
    x = X[run, ci]
    assert abs(x.mean() - uc.mu_run) / uc.mu_run < 0.02
    # 导叶 = slope·CF + intercept（mini 标定 resid_std=0 → 浮点级精确）
    resid = X[run, gi] - (uc.vane_slope * x + uc.vane_intercept)
    assert np.abs(resid).max() < 1e-6


def test_standby_off_reads(calib):
    states, X = _synth(calib, [(RUN, 800), (STANDBY, 700), (OFF, 400)])
    uc = calib.units[UNIT]
    ci = TPL.channel_index(UNIT, "current")
    sb = states[UNIT] == STANDBY
    off = states[UNIT] == OFF
    assert abs(X[sb, ci].mean() - uc.standby_mu) < 3.0 * uc.standby_sigma + 1.0
    assert abs(X[off, ci].mean() - uc.off_cf) < 0.1


def test_hf_fluctuation_level(calib):
    states, X = _synth(calib, [(RUN, 5000)])
    uc = calib.units[UNIT]
    ci = TPL.channel_index(UNIT, "current")
    d = np.diff(X[:, ci])                 # 含漂移贡献，仅对数量级
    assert 0.3 * uc.diff_std < d.std() < 2.5 * uc.diff_std


def test_fall_rise_shapes(calib):
    states, X = _synth(calib, [(RUN, 1000), (STANDBY, 500), (RUN, 1000)])
    ci = TPL.channel_index(UNIT, "current")
    thr = TPL.run_threshold
    col = X[:, ci]
    # 下降沿：低值段除首帧（大踏步点，可能仍 >thr）外全部落低值域
    assert np.all(col[1001:1500] < thr)
    # 首帧已下行（低于前值）——切换不是单点突变
    assert col[1000] < col[999]
    # 上升沿：RUN 首帧直接回到运行域（含两跳中间值 ≥150 > thr）
    assert col[1500] > thr and col[1501] > thr


def test_range_guard_all_channels(calib):
    states, X = _synth(calib, [(RUN, 1500), (STANDBY, 400), (RUN, 600)])
    for u in TPL.units:
        lo, hi = TPL.range_of("current")
        col = X[:, TPL.channel_index(u, "current")]
        assert col.min() >= lo and col.max() <= hi
        lo, hi = TPL.range_of("guide_vane")
        col = X[:, TPL.channel_index(u, "guide_vane")]
        assert col.min() >= lo and col.max() <= hi


def test_run_inside_no_outliers(calib):
    """RUN 段内部帧无 robust z>4.5 野值（SPIKE 检出语义的生成侧保证）。"""
    states, X = _synth(calib, [(RUN, 1500), (STANDBY, 400), (RUN, 600)])
    ci = TPL.channel_index(UNIT, "current")
    col = X[:, ci]
    mask = np.zeros(col.size, dtype=bool)
    for s, s0, ln in segments(states[UNIT]):
        if s == RUN and ln > 6:
            mask[s0 + 3:s0 + ln - 3] = True
    run = col[mask]
    med = float(np.median(run))
    mad = float(np.median(np.abs(run - med)))
    z = np.abs(0.6745 * (run - med) / mad)
    assert z.max() < 4.5


def test_low_cg_compliant(calib):
    """低值段：CG ≤ 6（规则 4/5）且段内压缩差分 ≤ 0.5（规则 8）。"""
    states, X = _synth(calib, [(RUN, 800), (STANDBY, 500), (OFF, 300)])
    gi = TPL.channel_index(UNIT, "guide_vane")
    cg = X[:, gi]
    for s, s0, ln in segments(states[UNIT]):
        if s == RUN:
            continue
        seg_vals = cg[s0:s0 + ln]
        assert np.all(seg_vals <= 6.0)
        assert np.all(np.abs(np.diff(seg_vals)) <= 0.5)


# ---------------------------------------------------------------- HF 预算回归
# 13# 实测标定快照（2026-09-17 冒烟）：未平滑 OU 漂移的分钟尺度增量与标定
# diff_std 双重计数 → 合成 ds=22.4 vs 参考 14.25（+57%）。
_13_MU, _13_BAND, _13_TAU_H = 14691.8883, 0.014866, 4.8388
_13_DS = 14.2464
_13_SIGMA = _13_BAND * _13_MU            # ≈218.4
_13_TAU_MIN = _13_TAU_H * 60.0           # ≈290.3


def test_drift_hf_residual_within_budget():
    """平滑漂移单独的 HF 残余 ≪ diff_std（未平滑时 ≈18 > ds_ref，必破预算）。"""
    from scada_sim.calibrate import _diff_std_lowpass
    from scada_sim.signals import _drift

    rng = np.random.default_rng(3)
    d = _drift(6000, _13_SIGMA, _13_TAU_MIN, rng)
    ds_d = _diff_std_lowpass(d, [(RUN, 0, 6000)])
    assert ds_d < 3.0                     # 未平滑 OU 该项 ≈18


def test_synth_diff_std_aligned_with_ref():
    """合成（平滑漂移 + AR(1)）的 diff_std 相对参考 ≤ ±30%（判据 3 回归）。"""
    from scada_sim.calibrate import _diff_std_lowpass
    from scada_sim.signals import _drift, _ou

    rng = np.random.default_rng(11)
    sigma_eps = _13_DS / np.sqrt(2.0 / (1.0 + AR1_RHO))
    x = _drift(6000, _13_SIGMA, _13_TAU_MIN, rng) \
        + _ou(6000, sigma_eps, -1.0 / np.log(AR1_RHO), rng)
    ds = _diff_std_lowpass(x, [(RUN, 0, 6000)])
    assert abs(ds - _13_DS) / _13_DS < 0.30


def test_run_mean_locked_to_reference(calib):
    """运行域均值锁定：段级抖动的有限样本偏差被消除（判据 3 run_mu ±2%）。

    单段轮换下未锁定时均值偏差 = 段级水平抖动量级（12# 实测 seg_level_std
    =625 / 4.9%，合成 +8.95%）；锁定后 RUN 帧时间加权均值精确锚定 mu_run，
    CG 按映射同步平移（vane_p50 / low_p50 不被破坏）。
    """
    uc = calib.units[UNIT]
    saved = uc.seg_level_std
    uc.seg_level_std = 300.0          # 放大抖动：单段实现下必然偏离（红灯）
    try:
        states, X = _synth(calib, [(RUN, 3000), (STANDBY, 800)])
    finally:
        uc.seg_level_std = saved
    run = states[UNIT] == RUN
    ci = TPL.channel_index(UNIT, "current")
    gi = TPL.channel_index(UNIT, "guide_vane")
    x = X[run, ci]
    assert abs(x.mean() - uc.mu_run) / uc.mu_run < 0.005
    # 导叶同步：中位数贴合参考 vane_p50（mini resid=0 → 精确映射）
    assert abs(float(np.median(X[run, gi])) - uc.vane_p50) < 1.0
