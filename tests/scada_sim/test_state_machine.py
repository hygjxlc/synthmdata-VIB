"""scada_sim.state_machine：episode 采样 / 段长夹逼 / 组合展开 / segments。"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scada_sim.state_machine import (  # noqa: E402
    OFF, REGIMES, RUN, STANDBY, expand_states, regime_cats,
    sample_episodes, segments)

_REV = {RUN: "H", STANDBY: "L", OFF: "-"}
_UNITS = ("11", "12", "13")

# mini 参考相位 B 只含主 5 组合（校准 _MAIN5 的同源集合）
_MAIN5 = {("H", "L", "-"), ("L", "H", "-"), ("L", "L", "H"),
          ("L", "L", "-"), ("-", "-", "-")}


def test_sample_total_length(calib):
    rng = np.random.default_rng(1)
    eps = sample_episodes(calib.regimes, 5000, rng)
    assert sum(L for _, L in eps) == 5000
    assert all(L >= 1 for _, L in eps)
    assert all(name in REGIMES or "/" in name for name, _ in eps)


def test_sample_lengths_within_clip(calib):
    rng = np.random.default_rng(2)
    eps = sample_episodes(calib.regimes, 50000, rng)
    assert len(eps) >= 10                      # 长样本持续轮换
    for name, L in eps[:-1]:                   # 末段被 n-total 截断
        lo, hi = calib.regimes.clip.get(name, (1.0, 1.0))
        assert lo - 1 <= L <= hi + 1, f"{name} 段长 {L} 越夹逼 [{lo},{hi}]"


def test_all_regimes_appear(calib):
    rng = np.random.default_rng(3)
    eps = sample_episodes(calib.regimes, 200000, rng)
    seen = {name for name, _ in eps}
    # mini shares：R11/R12/R13/NONE/STOP 非零 → 长样本均应出现（MIX 权重 0 不出现）
    assert {"R11", "R12", "R13", "NONE", "STOP"} <= seen
    assert "MIX" not in seen


def test_segments_structure():
    st = np.array([0, 0, 1, 1, 1, 2, 0], dtype=np.int8)
    assert segments(st) == [(RUN, 0, 2), (STANDBY, 2, 3), (OFF, 5, 1), (RUN, 6, 1)]
    # 空序列退化：单段
    assert segments(np.array([1, 1, 1], dtype=np.int8)) == [(STANDBY, 0, 3)]


def test_regime_cats_and_errors():
    assert regime_cats("R11") == ("H", "L", "-")
    assert regime_cats("R12") == ("L", "H", "-")
    assert regime_cats("L/-/-") == ("L", "-", "-")     # 组合串直通
    with pytest.raises(ValueError):
        regime_cats("L/-/-/-")                          # 长度不符
    with pytest.raises(ValueError):
        regime_cats("X/H/-")                            # 非法档位


def test_expand_states_combos(calib):
    rng = np.random.default_rng(4)
    n = 3000
    eps = sample_episodes(calib.regimes, n, rng)
    states = expand_states(eps, list(_UNITS), n)
    assert set(states) == set(_UNITS)
    for u in _UNITS:
        assert states[u].dtype == np.int8
        assert states[u].shape == (n,)
        assert set(np.unique(states[u])) <= {RUN, STANDBY, OFF}
    combos = set()
    for i in range(n):
        combos.add(tuple(_REV[int(states[u][i])] for u in _UNITS))
    assert combos <= _MAIN5                        # 组合恒属主 5
    assert len(combos) >= 4                        # 3000 帧内覆盖大多数模式
    # 全 OFF 帧（STOP）存在但占比低：判据 9 口径暗示
    all_off = np.ones(n, dtype=bool)
    for u in _UNITS:
        all_off &= (states[u] == OFF)
    assert 0.0 <= float(all_off.mean()) < 0.5


def test_expand_states_respects_total(calib):
    rng = np.random.default_rng(5)
    n = 1234
    eps = sample_episodes(calib.regimes, n, rng)
    states = expand_states(eps, list(_UNITS), n)
    # 每台状态变化帧数 = 段数-1（与 episode 展开一致）
    for u in _UNITS:
        assert segments(states[u])[0][1] == 0
        assert sum(L for _, _, L in segments(states[u])) == n


def test_sample_run_time_aligns_shares(calib):
    """v2 配额：R* 时间占比对齐 shares（mini clip 下界约束下有界偏差）。"""
    rng = np.random.default_rng(11)
    n = 43200
    eps = sample_episodes(calib.regimes, n, rng)
    assert sum(L for _, L in eps) == n
    tm: dict[str, int] = {}
    for name, L in eps:
        tm[name] = tm.get(name, 0) + L
    for r in ("R11", "R12", "R13"):          # 配额消耗式链条保证每台必现
        assert tm.get(r, 0) > 0
    # mini clip 下界（R11 1260）> shares×n/段数 的理想段长 → 占比上偏，
    # 但缺口由 GAP 桶吸收后偏差应受控
    assert tm["R11"] == pytest.approx(calib.regimes.shares["R11"] * n, rel=0.12)
    assert tm["R11"] > tm["R12"]


def test_sample_gap_flicker(calib):
    """GAP 块展开为 NONE/STOP 闪烁（均出现、段长合规、无 MIX 伪段）。"""
    rng = np.random.default_rng(12)
    eps = sample_episodes(calib.regimes, 20000, rng)
    names = {name for name, _ in eps}
    assert {"NONE", "STOP"} <= names
    assert "MIX" not in names                  # mini micro_share[MIX] == 0
    assert {"R11", "R12", "R13"} <= names
    for name, L in eps:
        lo, hi = calib.regimes.clip.get(name, (1.0, float("inf")))
        assert lo - 1 <= L <= hi + 1, f"{name} 段长 {L} 越夹逼 [{lo},{hi}]"
