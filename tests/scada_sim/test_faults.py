"""scada_sim.faults：窗口切片 / 幅度与检出语义 / 无越界 / expected_findings。

检出断言复刻 noisecheck csv_scada 检查器语义（robust z 4.5 / 恒定段 60min /
量程任一点），作为判据 5 的生成侧证据。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scada_sim import features  # noqa: E402
from scada_sim.faults import (  # noqa: E402
    SPIKE_LEVEL, WEAR_LEVELS, expected_findings, inject, window_slice)
from scada_sim.signals import synthesize_clean  # noqa: E402
from scada_sim.state_machine import OFF, RUN, STANDBY  # noqa: E402
from scada_sim.task import (  # noqa: E402
    AssetSpec, CalibrationSpec, FaultSpec, FaultWindow, OperatingSpec,
    SynthesisSpec, TaskConfig)
from scada_sim.template import get_template  # noqa: E402

TPL = get_template("oxidation_fan")
UNITS = ["11", "12", "13"]
W0, W1 = 1440, 2880                      # 小样本窗口（1 天 / 共 ~2 天）


def _task(fault_type="none", severity="mild", subtype=None, signal="current",
          unit="11", days=30.0, start=1.0, dur=1.0):
    w = None if fault_type == "none" else FaultWindow(start_day=start,
                                                      duration_days=dur)
    return TaskConfig(
        task_id="SYN-SCADA-20260917-001", config_ver="test",
        asset=AssetSpec(),
        fault=FaultSpec(type=fault_type, severity=severity, target_unit=unit,
                        signal=signal, sensor_subtype=subtype, window=w),
        operating=OperatingSpec(duration_days=days),
        calibration=CalibrationSpec(source="test"),
        synthesis=SynthesisSpec(seed=42))


def _synth(calib, segs, seed=42):
    n = sum(L for _, L in segs)
    st = np.empty(n, dtype=np.int8)
    pos = 0
    for s, L in segs:
        st[pos:pos + L] = s
        pos += L
    states = {u: st.copy() for u in UNITS}
    rng = np.random.default_rng(seed)
    X = synthesize_clean(calib, TPL, states, n, rng)
    return states, X


def _inject(calib, task, states, X, seed=7):
    return inject(task, calib, TPL, X, states, np.random.default_rng(seed))


def _robust_z(col):
    run = col > TPL.run_threshold
    vals = col[run]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    return np.abs(0.6745 * (vals - med) / mad), run


def _longest_constant_run(x, min_len):
    """noisecheck 同款恒定段检测：np.diff==0 连续段（精确相等）。"""
    eq = np.diff(x) == 0
    idx = np.flatnonzero(eq)
    if idx.size == 0:
        return None
    breaks = np.flatnonzero(np.diff(idx) != 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [idx.size - 1]))
    best = None
    for a, b in zip(starts, ends):
        seg_start = int(idx[a])
        seg_len = int(idx[b]) - seg_start + 2
        if seg_len >= min_len and (best is None or seg_len > best[1]):
            best = (seg_start, seg_len)
    return best


# ---------------------------------------------------------------- 基础

def test_window_slice():
    t = _task("wear", start=5.0, dur=15.0)
    assert window_slice(t, 43200) == (7200, 28800)
    assert window_slice(t, 10000) == (7200, 10000)      # 右端收口
    assert window_slice(_task("none"), 1000) == (0, 0)


def test_none_returns_copy(calib):
    states, X = _synth(calib, [(RUN, 500)])
    X2, meta = _inject(calib, _task("none"), states, X)
    assert X2 is not X and np.array_equal(X2, X)
    assert meta["fault"] == "none" and meta["detail"] == {}


# ---------------------------------------------------------------- wear

def test_wear_visibility_and_soft_cap(calib):
    states, X = _synth(calib, [(RUN, 3000)])
    uc = calib.units["11"]
    ci = TPL.channel_index("11", "current")
    gi = TPL.channel_index("11", "guide_vane")
    X2, meta = _inject(calib, _task("wear", severity="severe"), states, X)
    k_w, a_w, c_w = WEAR_LEVELS["severe"]
    # 判据 5 折算口径：线性趋势首尾 1/4 段均值差 ≈ 0.75×设计幅度
    head = X2[1440:1800, ci].mean()
    tail = X2[2520:2880, ci].mean()
    design = k_w * uc.mu_run
    assert tail - head == pytest.approx(0.75 * design, rel=0.25)
    # 导叶补偿：窗口内相对时长线性叠加（尾部 t≈0.875）
    d_cg = X2[2520:2880, gi].mean() - X[2520:2880, gi].mean()
    assert d_cg == pytest.approx(c_w * 0.875, abs=0.3)
    # 软墙：全程不穿包络（规则 1）
    lo, hi = TPL.range_of("current")
    assert X2[:, ci].max() <= hi and X2[:, ci].min() >= lo
    # 窗口外不受影响
    assert np.array_equal(X2[:1300, ci], X[:1300, ci])
    assert meta["detail"]["k_w"] == k_w


def test_wear_gain_diff_immune_to_seg_offset(calib):
    """段级水平差下：信号口径被抵消，注入增量口径仍达判据 5 阈值。

    回归根因（demo seed 42 实测）：窗口内 2 个 RUN 段水平 +163.5/-48.2，
    信号口径 106.8 < 175.3 误判“故障不可见”；增量口径 255.9 正确通过。
    """
    n = 2880
    uc = calib.units["11"]
    ci = TPL.channel_index("11", "current")
    gi = TPL.channel_index("11", "guide_vane")
    rng = np.random.default_rng(5)
    X = np.zeros((n, len(TPL.data_columns())))
    X[:, ci] = uc.mu_run + rng.normal(0.0, 20.0, n)
    X[1440:1800, ci] += 163.5                     # 段 A 水平（demo 实测口径）
    X[2520:2880, ci] -= 48.2                      # 段 B 水平（差 -211.7）
    X[:, gi] = 80.0
    st = np.full(n, STANDBY, dtype=np.int8)
    st[1440:1800] = RUN
    st[2520:2880] = RUN
    states = {u: st.copy() for u in UNITS}
    X2, _ = _inject(calib, _task("wear", severity="mild"), states, X)

    k_w = WEAR_LEVELS["mild"][0]
    need = 0.8 * 0.75 * k_w * float(uc.mu_run)
    gain = features.wear_head_tail_gain(X, X2, ci, (W0, W1))
    signal = features.wear_head_tail_diff(X2, ci, (W0, W1))
    assert gain >= need                           # 增量口径：故障可见
    assert signal < need                          # 信号口径：被水平差抵消


# ---------------------------------------------------------------- surge

def test_surge_amplitude_and_fft_peak(calib):
    states, X = _synth(calib, [(RUN, 3000)])
    uc = calib.units["11"]
    ci = TPL.channel_index("11", "current")
    X2, meta = _inject(calib, _task("surge", severity="moderate"), states, X)
    amp = float(meta["detail"]["A"])
    assert amp == pytest.approx(0.03 * uc.mu_run, rel=1e-9)
    res = (X2 - X)[W0:W1, ci]
    t = np.arange(W0, W1) - W0
    burst_on = (t % 120) < 60
    assert res[burst_on].max() > 0.8 * amp          # 振荡极值可见
    assert res[burst_on].min() < -0.8 * amp
    lo, hi = TPL.range_of("current")
    assert X2[:, ci].max() <= hi
    # 判据 5 谱峰：f=1/15 处 ≥3× 邻域中位数
    n = W1 - W0
    spec = np.abs(np.fft.rfft((X2[W0:W1, ci] - X2[W0:W1, ci].mean())
                              * np.hanning(n)))
    k = int(round(n / 15.0))                        # 周期 15min
    half, excl = 40, 4
    band = spec[max(k - half, 1):k + half + 1].copy()
    c = k - max(k - half, 1)
    band[max(c - excl, 0):c + excl + 1] = 0.0
    neigh = band[band > 0.0]
    assert spec[k] / max(float(np.median(neigh)), 1e-12) >= 3.0


def test_surge_gain_peak_ratio_immune_to_gating(calib):
    """非 RUN 帧低值域稀释信号口径；注入增量口径谱峰比仍达判据 5 阈值。

    回归根因（demo seed 42 实测）：窗口内 RUN 帧仅 46%（~20 vs ~14600 电平
    差）+ burst 占空比 20% → 信号口径谱峰比 1.26 < 3.0 误判“故障不可见”；
    增量口径 10.0 通过。本构造（两段 RUN + 大面积低值段）复刻同型结构。
    """
    n = 2880
    st = np.full(n, STANDBY, dtype=np.int8)
    st[1440:1800] = RUN
    st[2520:2880] = RUN
    states = {u: st.copy() for u in UNITS}
    X = synthesize_clean(calib, TPL, states, n, np.random.default_rng(42))
    X2, _ = _inject(calib, _task("surge", severity="mild"), states, X)

    ci = TPL.channel_index("11", "current")
    period = 30.0                                # mild 档周期（demo 同参数）
    signal = features.surge_fft_peak_ratio(X2, ci, (W0, W1), period)
    gain = features.surge_gain_fft_peak_ratio(X, X2, ci, (W0, W1), period)
    assert signal < 3.0                          # 信号口径：被稀释（实测 0.28）
    assert gain >= 3.0                           # 增量口径：通过（实测 6.27）


# ---------------------------------------------------------------- freeze

def test_freeze_exact_constant_and_guard(calib):
    states, X = _synth(calib, [(RUN, 1200), (STANDBY, 600), (RUN, 1200)])
    ci = TPL.channel_index("11", "current")
    X2, meta = _inject(calib, _task("sensor", subtype="freeze"), states, X)
    col = X2[:, ci]
    det = meta["detail"]
    assert det["length"] == 240
    # 候选起点：窗口内首个连续 RUN 内部段（第二段 [1800,3000) + guard=3）
    assert det["start_abs"] == 1800 + 3
    # 恒定段检出（noisecheck 语义）：≥60min 且段内 CF>100
    seg = _longest_constant_run(col, 60)
    assert seg is not None
    s, ln = seg
    assert ln >= 240
    assert np.all(col[s:s + ln] > 100)              # 段内运行域（检出豁免条件）
    assert np.all(col[s:s + ln] == col[s])          # 精确等值 → diff==0
    # 低值段未被冻结（standby 噪声保留）
    sb = X2[1200:1800, ci]
    assert not np.all(sb == sb[0])
    # 窗口外（>W1）不受影响
    assert np.array_equal(X2[W1:, ci], X[W1:, ci])


def test_freeze_guide_vane_channel(calib):
    states, X = _synth(calib, [(RUN, 3000)])
    gi = TPL.channel_index("11", "guide_vane")
    X2, meta = _inject(calib, _task("sensor", subtype="freeze", signal="guide_vane"),
                       states, X)
    col = X2[:, gi]
    seg = _longest_constant_run(col, 60)
    assert seg is not None and seg[1] >= 240
    # CF 通道未被动
    ci = TPL.channel_index("11", "current")
    assert np.array_equal(X2[:, ci], X[:, ci])
    assert meta["signal"] == "guide_vane"


# ---------------------------------------------------------------- step

def test_step_invisible_to_spike(calib):
    """50/50 电平位移对 MAD 检出不可见（数学论证），expected=[]。"""
    states, X = _synth(calib, [(RUN, 3000)])
    ci = TPL.channel_index("11", "current")
    X2, meta = _inject(calib, _task("sensor", subtype="step", severity="moderate"),
                       states, X)
    uc = calib.units["11"]
    assert meta["detail"]["delta"] == pytest.approx(0.02 * uc.mu_run)
    z, _ = _robust_z(X2[:, ci])
    assert z.max() < 4.5
    assert expected_findings(_task("sensor", subtype="step"), calib) == []
    # 跳变起点 = 窗口起点（窗口内首个 RUN 内部帧；段内 guard=3 已在窗内）
    assert meta["detail"]["start_abs"] == W0


# ---------------------------------------------------------------- spike

def test_spike_all_injected_hit_and_bounded(calib):
    states, X = _synth(calib, [(RUN, 1200), (STANDBY, 600), (RUN, 1200)])
    ci = TPL.channel_index("11", "current")
    X2, meta = _inject(calib, _task("sensor", subtype="spike", severity="severe"),
                       states, X)
    col0, col1 = X[:, ci], X2[:, ci]
    factor, rate = SPIKE_LEVEL["severe"]
    n_exp = int(round(rate * (W1 - W0)))
    assert meta["detail"]["n_points"] == n_exp
    inj = np.flatnonzero(col1 != col0)
    assert inj.size == n_exp
    # 全部落在窗口 ∩ RUN 内部（guard=3）
    assert inj.min() >= 1200 + 3 and inj.max() < W1
    # σ_ref = 注入前运行域 MAD/0.6745（实测）
    run0 = col0 > TPL.run_threshold
    med0 = float(np.median(col0[run0]))
    sig0 = float(np.median(np.abs(col0[run0] - med0))) / 0.6745
    assert meta["detail"]["sigma_ref"] == pytest.approx(sig0, rel=1e-9)
    # 幅度 = factor×σ_ref（不因越量程被夹断）
    delta = np.abs(col1[inj] - col0[inj])
    assert np.allclose(delta, factor * sig0, rtol=0.02)
    # 检出：注入集合 ⊆ 命中集合（过渡点允许自然命中）；ratio > 0.0005
    z, run = _robust_z(col1)
    hit_idx = np.flatnonzero(run)[z > 4.5]
    assert set(hit_idx.tolist()) >= set(inj.tolist())
    assert hit_idx.size - n_exp <= 2                # 自然命中（过渡带）受控
    ratio = hit_idx.size / float(run.sum())
    assert ratio > 0.0005
    # 窗口外与量程
    assert np.array_equal(col1[:W0], col0[:W0])
    assert np.array_equal(col1[W1:], col0[W1:])
    lo, hi = TPL.range_of("current")
    assert col1.max() <= hi and col1.min() >= lo


# ---------------------------------------------------------------- drift

def test_drift_linear_and_no_clip(calib):
    states, X = _synth(calib, [(RUN, 3000)])
    ci = TPL.channel_index("11", "current")
    X2, meta = _inject(calib, _task("sensor", subtype="drift"), states, X)
    col0, col1 = X[:, ci], X2[:, ci]
    # 注入残差 = 线性漂移（斜率 rate×量程/天），与信号自身趋势无关
    t = np.arange(W0, W1) / 1440.0                  # 窗口内天数
    res = col1[W0:W1] - col0[W0:W1]
    k, _ = np.polyfit(t, res, 1)
    assert k == pytest.approx(0.01 * TPL.span_of("current"), rel=0.01)
    assert res[0] == pytest.approx(0.0, abs=1e-9)
    # 窗口末增量精确（不夹逼路径断言）
    assert col1[W1 - 1] - col0[W1 - 1] == pytest.approx(0.01 * 16500 * 1439 / 1440,
                                                        abs=1.0)
    # 缓变漂移不触发野值（MAD 被铺开）
    z, _ = _robust_z(col1)
    assert z.max() < 4.5


# ---------------------------------------------------------------- expected

def test_expected_findings_matrix(calib):
    assert expected_findings(_task("none"), calib) == []
    assert expected_findings(_task("wear", severity="severe"), calib) == []
    assert expected_findings(_task("surge", severity="severe"), calib) == []
    assert expected_findings(
        _task("sensor", subtype="freeze"), calib) == ["SCADA_CSV_FREEZE"]
    assert expected_findings(
        _task("sensor", subtype="spike"), calib) == ["SCADA_CSV_SPIKE"]
    assert expected_findings(_task("sensor", subtype="step"), calib) == []
    # drift u11（μ0≈14.6k）：mild 15 天 → 14.6k+2.475k > 16.5k 越界
    d15 = _task("sensor", subtype="drift", start=5.0, dur=15.0)
    assert expected_findings(d15, calib) == [
        "SCADA_CSV_RANGE", "RANGE_DCS_FAN_CURRENT"]
    # drift u12（μ0≈12.8k）：同参数不越界 → 零声明
    d12 = _task("sensor", subtype="drift", unit="12", start=5.0, dur=15.0)
    assert expected_findings(d12, calib) == []
    # guide_vane：mild 15 天 ≈ 95.4 < 102；moderate ≈ 142 > 102
    g_mild = _task("sensor", subtype="drift", signal="guide_vane",
                   start=5.0, dur=15.0)
    assert expected_findings(g_mild, calib) == []
    g_mod = _task("sensor", subtype="drift", severity="moderate",
                  signal="guide_vane", start=5.0, dur=15.0)
    assert expected_findings(g_mod, calib) == [
        "SCADA_CSV_RANGE", "RANGE_DCS_FAN_VANE"]


def test_drift_out_of_range_reachable(calib):
    """drift 越界路径可达：2 天窗口结束时穿过 16500 包络。"""
    states, X = _synth(calib, [(RUN, 4500)])
    ci = TPL.channel_index("11", "current")
    task = _task("sensor", subtype="drift", severity="severe",
                 start=1.0, dur=2.0)
    X2, _ = _inject(calib, task, states, X)
    col = X2[:, ci]
    assert col[4300] > 16500                        # 越界（RANGE 检出路径）
    assert col[1300] <= 16500                       # 窗口前正常
