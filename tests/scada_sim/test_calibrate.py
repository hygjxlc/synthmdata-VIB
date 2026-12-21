"""scada_sim.calibrate：相位切分 / 单台标定 / 联合 regime 层 / CSV 探针。

mini 参考（conftest）五段轮换：11# 跑 1200 → 12# 跑 500 → 13# 跑 500 →
无运行 300 → 全停 200。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scada_sim.calibrate import calibrate, calib_to_json  # noqa: E402

PHASE_A = 120
SEG_LENS = (1200, 500, 500, 300, 200)
N_PHASE_B = sum(SEG_LENS)


@pytest.fixture
def calib(mini_parquet, mini_raw_csv):
    return calibrate(mini_parquet, raw_csv=mini_raw_csv)


# ---------------------------------------------------------------- 相位切分

def test_phase_split(calib):
    assert calib.phase_b_start == PHASE_A
    assert calib.scale_mode == "phase_b"
    assert calib.run_threshold == 100.0
    assert calib.off_threshold == 1.0


def test_phase_a_too_short_raises(mini_parquet):
    with pytest.raises(ValueError, match="相位切片过短"):
        calibrate(mini_parquet, scale_mode="phase_a")


# ---------------------------------------------------------------- 单台标定

def test_run_stats(calib):
    for u, mu in (("11", 14600.0), ("12", 12800.0), ("13", 14700.0)):
        assert calib.units[u].mu_run == pytest.approx(mu, rel=0.01)


def test_run_lens_and_baseline(calib):
    assert calib.units["11"].run_lens == [1200]
    assert calib.units["12"].run_lens == [500]
    assert calib.units["13"].run_lens == [500]
    # 运行段间基线水平 std：三段仅一段运行 → 单段时定义为 0
    assert calib.units["11"].seg_level_std == 0.0


def test_diff_std_long_run_only(calib):
    # 11# 段 1200 ≥ 1000：白噪声 σ=30 → HF 残差 diff std ≈ 30·√2·0.99
    assert calib.units["11"].diff_std == pytest.approx(42.0, rel=0.4)
    # 12#/13# 段 500 < 1000 → 无长段，口径置 0
    assert calib.units["12"].diff_std == 0.0
    assert calib.units["13"].diff_std == 0.0


def test_vane_fit_exact_linear(calib):
    for u, (a, b) in (("11", (0.004, 20.0)), ("12", (0.006, -10.0)),
                      ("13", (-0.002, 120.0))):
        assert calib.units[u].vane_slope == pytest.approx(a, rel=1e-6)
        assert calib.units[u].vane_intercept == pytest.approx(b, rel=1e-6)
        assert calib.units[u].vane_resid_std < 1e-6


def test_standby_and_off_reads(calib):
    assert calib.units["11"].standby_mu == pytest.approx(20.0, rel=0.15)
    assert calib.units["12"].standby_mu == pytest.approx(12.0, rel=0.2)
    assert calib.units["11"].standby_cg == pytest.approx(-0.42, abs=0.02)
    # 段 4 全停：三台 OFF 读数均应 ≤ 0.9（判 OFF 阈值为 1.0）
    for u in ("11", "12", "13"):
        assert calib.units[u].off_cf <= 0.9


def test_switch_counts_and_init_dist(calib):
    uc = calib.units["11"]          # RUN→SB→OFF 各一次
    assert uc.switch_counts[0, 1] == 1
    assert uc.switch_counts[1, 2] == 1
    assert uc.switch_counts.sum() == 2
    assert uc.init_dist.sum() == pytest.approx(1.0)
    assert uc.init_dist[0] == pytest.approx(1200 / N_PHASE_B, abs=1e-9)


def test_transition_params(calib):
    # 过渡带在 mini 数据中为瞬变（单步切换）：steps / ratio 仍应合法
    uc = calib.units["11"]
    assert 0.0 <= uc.trans_up_two_p <= 1.0
    assert len(uc.trans_down_ratio1) == 2
    assert uc.trans_down_ratio1[0] <= uc.trans_down_ratio1[1]
    assert set(uc.trans_down_steps) <= {1, 2, 3, 4, 5, 6}


# ---------------------------------------------------------------- 联合 regime 层

def test_regime_shares(calib):
    sh = calib.regimes.shares
    assert sum(sh.values()) == pytest.approx(1.0, abs=1e-9)
    assert sh["R11"] == pytest.approx(1200 / N_PHASE_B, abs=1e-9)
    assert sh["R12"] == pytest.approx(500 / N_PHASE_B, abs=1e-9)
    assert sh["R13"] == pytest.approx(500 / N_PHASE_B, abs=1e-9)
    assert sh["NONE"] == pytest.approx(300 / N_PHASE_B, abs=1e-9)
    assert sh["STOP"] == pytest.approx(200 / N_PHASE_B, abs=1e-9)
    assert sh["MIX"] == 0.0


def test_regime_lens_and_trans(calib):
    rg = calib.regimes
    assert rg.lens["R11"] == [1200]
    assert rg.lens["R12"] == [500]
    assert rg.lens["R13"] == [500]
    assert rg.lens["NONE"] == [300]
    assert rg.lens["STOP"] == [200]
    assert rg.trans.shape == (6, 6)
    assert rg.trans.sum(axis=1) == pytest.approx([1.0] * 6, abs=1e-9)
    # R11 → R12 转移（唯一后继）应为该行最大值
    assert rg.trans[0].argmax() == 1
    assert rg.mix_weights == []


def test_regime_clip_ordered(calib):
    for r in ("R11", "R12", "R13"):
        lo, hi = calib.regimes.clip[r]
        assert hi > lo, f"{r} clip 反向：{(lo, hi)}"
    # 单段时 p10 == p90：clip 应围绕段长 1200 收口
    lo, hi = calib.regimes.clip["R11"]
    assert lo == pytest.approx(1200 * 1.05, rel=1e-6)
    assert hi == pytest.approx(1200 * 1.05 * 1.05, rel=1e-6)


def test_regime_layered_params(calib):
    """v2 分层采样参数：GAP 块合并 / 宏观转移 / 微观占比与转移。"""
    rg = calib.regimes
    # mini 相位 B：R11[1200] R12[500] R13[500] 后接 NONE[300]+STOP[200]
    # → 相邻非 R* 段合并为 1 个 GAP 块
    assert rg.gap_lens == [500]
    assert rg.macro_trans.shape == (4, 4)
    assert rg.macro_trans.sum(axis=1) == pytest.approx([1.0] * 4, abs=1e-9)
    # 宏观链 R11 → R12 → R13 → GAP：各行唯一后继占优
    assert rg.macro_trans[0].argmax() == 1
    assert rg.macro_trans[1].argmax() == 2
    assert rg.macro_trans[2].argmax() == 3
    # GAP 内 NONE 300 / STOP 200
    assert rg.micro_share["NONE"] == pytest.approx(0.6, abs=1e-9)
    assert rg.micro_share["STOP"] == pytest.approx(0.4, abs=1e-9)
    assert rg.micro_share["MIX"] == 0.0
    assert rg.micro_trans.shape == (3, 3)
    assert rg.micro_trans.sum(axis=1) == pytest.approx([1.0] * 3, abs=1e-9)


def test_layered_params_jsonable(calib):
    j = calib_to_json(calib)
    assert j["regimes"]["gap_lens"] == [500]
    assert len(j["regimes"]["macro_trans"]) == 4
    assert len(j["regimes"]["macro_trans"][0]) == 4
    assert j["regimes"]["micro_share"]["NONE"] == pytest.approx(0.6, abs=1e-9)
    assert len(j["regimes"]["micro_trans"]) == 3


# ---------------------------------------------------------------- CSV 探针

def test_csv_probe(calib):
    p = calib.probe
    assert p.header_line.startswith("$Timestamp,$SegmentID,")
    assert p.encoding == "gbk"
    assert p.line_ending == "\r\n"
    assert p.decimals == 6
    assert p.segment_id_value == 0
    # 全字段无补零（mini CSV 中月/秒为 1 位 → 全局证据判定不补零）
    assert p.dt_fmt == {"month_lz": False, "day_lz": False, "hour_lz": False,
                        "minute_lz": False, "second_lz": False}


# ---------------------------------------------------------------- 参考统计与序列化

def test_reference_stats(calib):
    ref = calib.reference_stats
    assert sum(ref["patterns"].values()) == pytest.approx(1.0, abs=1e-9)
    assert ref["patterns"]["H/L/-"] == pytest.approx(1200 / N_PHASE_B, abs=1e-9)
    for key in ("run_len_p", "run_mu", "run_diff_std", "vane_p50",
                "low_p50", "hourly_band"):
        assert set(ref[key]) == {"11", "12", "13"}
    assert ref["run_mu"]["11"] == pytest.approx(14600.0, rel=0.01)


def test_calib_to_json_roundtrip(calib):
    j = calib_to_json(calib)
    text = json.dumps(j)            # 无 numpy 类型残留
    assert "$Timestamp" in j["probe"]["header_line"]
    assert isinstance(j["units"]["11"]["run_lens"][0], int)
    assert isinstance(j["units"]["11"]["mu_run"], float)
    assert isinstance(j["regimes"]["trans"], list)
    assert len(j["regimes"]["trans"]) == 6
    assert len(text) > 500
