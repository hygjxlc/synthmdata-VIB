"""scada_sim.physics_rules：9 条规则求值 —— 合法样本全过 + 逐规则单命中 + 空集语义 + 白名单安全。

构造方式：段计划 {unit: [(kind, 段长, CF 值, CG 值)]} → n×6 矩阵直调引擎；
违规样本只在合法基准上动一处，断言"恰好命中该 id"（防连带误报）。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scada_sim.physics_rules import (RuleEngine, RuleError, channel_cols,  # noqa: E402
                                     evaluate_constraint, rule_violations)
from scada_sim.template import get_template  # noqa: E402

UNITS = ("11", "12", "13")
RULE_IDS = {
    "RANGE_DCS_FAN_CURRENT", "RANGE_DCS_FAN_VANE", "COUPL_FAN_RUN_LINK",
    "COUPL_FAN_STOP_VANE", "COUPL_FAN_STANDBY_VANE", "TSEQ_FAN_SWITCH_RATE",
    "TSEQ_FAN_RUN_DWELL", "TSEQ_FAN_HOLD_STABLE", "COUPL_FAN_ROTATION",
}

# 合法基准（每台 2000 帧）：三台轮换运行；低值域导叶 ≤5 且相邻稳定；无中值带滞留
BASE = {
    "11": [("RUN", 800, 5000.0, 60.0), ("SB", 300, 50.0, 3.2), ("OFF", 900, 0.2, 3.0)],
    "12": [("SB", 800, 45.0, 4.0), ("RUN", 600, 4500.0, 55.0), ("OFF", 600, 0.1, 3.8)],
    "13": [("OFF", 500, 0.3, 2.0), ("RUN", 900, 5200.0, 65.0), ("SB", 600, 48.0, 2.2)],
}


def _plan(**over) -> dict:
    p = {u: list(BASE[u]) for u in UNITS}
    p.update(over)
    return p


def _build(plan: dict | None = None) -> np.ndarray:
    """段计划 → n×6 数值矩阵（列序 = units × (current, guide_vane)）。"""
    plan = plan or BASE
    n = sum(seg[1] for seg in plan["11"])
    X = np.empty((n, 6), dtype=np.float64)
    for k, u in enumerate(UNITS):
        cf: list[float] = []
        cg: list[float] = []
        for _kind, L, v_cf, v_cg in plan[u]:
            cf.extend([v_cf] * L)
            cg.extend([v_cg] * L)
        assert len(cf) == n, f"{u} 段总长 {len(cf)} != {n}"
        X[:, 2 * k] = cf
        X[:, 2 * k + 1] = cg
    return X


def _hits(X: np.ndarray) -> set[str]:
    cols = channel_cols(X, get_template("oxidation_fan"))
    return {v["id"] for v in rule_violations(cols)}


# ---------------------------------------------------------------- 加载 / 映射

def test_engine_loads_nine_rules_and_meta():
    engine = RuleEngine.load()
    assert len(engine.rules) == 9
    assert {r["id"] for r in engine.rules} == RULE_IDS
    assert engine.rules_ver == "oxidation_fan-v1"
    assert engine.rules_total == 9 and engine.rules_target == 50
    # usage.modes 过滤：本文件仅声明 accept；未列模式无规则可用
    assert len(RuleEngine.load(mode="accept").rules) == 9
    assert len(RuleEngine.load(mode="generate").rules) == 0


def test_channel_cols_mapping():
    tpl = get_template("oxidation_fan")
    X = _build()
    cols = channel_cols(X, tpl)
    assert set(cols) == {"CF001", "CF002", "CF003", "CG001", "CG002", "CG003"}
    for i, u in enumerate(UNITS):
        assert np.array_equal(cols[f"CF{i + 1:03d}"],
                              X[:, tpl.channel_index(u, "current")])
        assert np.array_equal(cols[f"CG{i + 1:03d}"],
                              X[:, tpl.channel_index(u, "guide_vane")])


# ---------------------------------------------------------------- 合法 / 违规

def test_legal_sample_all_pass():
    assert _hits(_build()) == set()


def test_violation_payload_fields():
    X = _build()
    X[5, 0] = 17000.0
    viol = rule_violations(channel_cols(X, get_template("oxidation_fan")))
    assert len(viol) == 1
    assert viol[0]["severity"] == "error"
    assert "量程" in viol[0]["message"]


def test_violation_current_range():
    X = _build()
    X[5, 0] = 17000.0                                   # CF001 越上限 16500
    assert _hits(X) == {"RANGE_DCS_FAN_CURRENT"}


def test_violation_vane_range():
    X = _build()
    X[5, 1] = 110.0                                     # CG001 越上限 102
    assert _hits(X) == {"RANGE_DCS_FAN_VANE"}


def test_violation_run_link():
    X = _build()
    X[:800, 1] = 10.0                                   # 11# 运行段导叶 p05 塌陷
    assert _hits(X) == {"COUPL_FAN_RUN_LINK"}


def test_violation_stop_vane():
    # 13# 插入 20 帧短停机（< 60min 不构成 long_standby，避免 STANDBY 连带）
    plan = _plan(**{"13": [("RUN", 200, 5200.0, 65.0), ("STOP", 20, 0.8, 8.0),
                           ("RUN", 1780, 5200.0, 65.0)]})
    assert _hits(_build(plan)) == {"COUPL_FAN_STOP_VANE"}


def test_violation_standby_vane():
    plan = _plan(**{"11": [("RUN", 100, 5000.0, 60.0), ("SB", 1900, 50.0, 7.0)]})
    assert _hits(_build(plan)) == {"COUPL_FAN_STANDBY_VANE"}


def test_violation_switch_rate():
    X = _build()
    X[100:120, 0] = 500.0                               # 中值带 (100,1000) 滞留 20 帧
    assert _hits(X) == {"TSEQ_FAN_SWITCH_RATE"}


def test_violation_run_dwell():
    plan = _plan(**{"11": [("RUN", 5, 5000.0, 60.0), ("SB", 1995, 50.0, 3.2)]})
    assert _hits(_build(plan)) == {"TSEQ_FAN_RUN_DWELL"}


def test_violation_hold_stable():
    X = _build()
    X[1000, 1] = 2.0                                    # 低值域导叶单帧跳变 1.2
    assert _hits(X) == {"TSEQ_FAN_HOLD_STABLE"}


def test_violation_rotation():
    # 三台全停机（CF ≤ 1 覆盖全部帧）：ROTATION 违规；同时验证无 RUN 段空集语义
    plan = _plan(**{"11": [("OFF", 2000, 0.2, 2.0)],
                    "12": [("OFF", 2000, 0.2, 2.0)],
                    "13": [("OFF", 2000, 0.2, 2.0)]})
    hits = _hits(_build(plan))
    assert hits == {"COUPL_FAN_ROTATION"}
    assert "TSEQ_FAN_RUN_DWELL" not in hits              # min_run_length 空集 → inf
    assert "COUPL_FAN_RUN_LINK" not in hits              # count(CF>100)==0 短路
    assert "TSEQ_FAN_SWITCH_RATE" not in hits            # 无中值带帧


def test_empty_masks_no_false_positive():
    # 三台全运行：停机/备用/低值域掩码均为空集 → maxv/-inf、max_abs_diff → 0，不误报
    plan = _plan(**{"11": [("RUN", 2000, 5000.0, 60.0)],
                    "12": [("RUN", 2000, 5000.0, 60.0)],
                    "13": [("RUN", 2000, 5000.0, 60.0)]})
    assert _hits(_build(plan)) == set()


# ---------------------------------------------------------------- 维度② 明细 / 加权计分 / 位置

def test_evaluate_detail_clean_weighted():
    from scada_sim.physics_rules import evaluate_rules_detail
    X = _build()
    d = evaluate_rules_detail(channel_cols(X, get_template("oxidation_fan")))
    assert d["total"] == 9 and d["passed"] == 9 and d["violated"] == 0
    assert d["score"] == 1.0 and d["pass_rate"] == 1.0
    assert d["raw_score"] == 1.0 and d["exempted"] == 0
    assert d["weights"] == {"error": 3.0, "warning": 1.0}
    assert d["rules_ver"] == "oxidation_fan-v1"
    assert d["rules_total"] == 9 and d["rules_target"] == 50
    assert d["rules_coverage"] == "9/50"
    assert all(r["status"] == "passed" and r["position"] is None
               for r in d["rules"])
    assert all(r["action"] and r["scope"] and r["trigger"]
               for r in d["rules"])


def test_evaluate_detail_weighted_score_and_position():
    from scada_sim.physics_rules import evaluate_rules_detail
    X = _build()
    X[5, 0] = 17000.0
    d = evaluate_rules_detail(channel_cols(X, get_template("oxidation_fan")))
    assert d["violated"] == 1 and d["passed"] == 8
    assert d["pass_rate"] == pytest.approx(8 / 9)
    # 权重分母 = 4 error×3 + 5 warning×1 = 17；一条 error 违规 → (17−3)/17
    assert d["score"] == pytest.approx(14 / 17)
    assert d["raw_score"] == pytest.approx(14 / 17)
    assert d["exempted"] == 0
    v = d["violations"][0]
    assert v["rule_id"] == "RANGE_DCS_FAN_CURRENT"
    assert v["severity"] == "error"
    pos = v["position"]
    assert pos["kind"] == "frames" and pos["first_frame"] == 5
    assert pos["last_frame"] == 5 and pos["ranges"] == [[5, 5]]
    assert "CF001" in pos["variables"]


def test_expected_ids_exempt_from_score():
    """expected 命中的违规项：保留留痕但豁免（score 不计入分母，raw_score 仍还原）。"""
    from scada_sim.physics_rules import evaluate_rules_detail
    X = _build()
    X[5, 0] = 17000.0
    d = evaluate_rules_detail(channel_cols(X, get_template("oxidation_fan")),
                              expected_ids=("RANGE_DCS_FAN_CURRENT",))
    assert d["violated"] == 0 and d["exempted"] == 1
    assert d["passed"] == 8 and d["total"] == 9
    assert d["score"] == 1.0
    assert d["raw_score"] == pytest.approx(14 / 17)
    v = d["violations"][0]
    assert v["exempted"] is True
    row = [r for r in d["rules"] if r["id"] == "RANGE_DCS_FAN_CURRENT"][0]
    assert row["status"] == "expected_failed" and row["exempted"] is True


def test_trigger_skip_not_in_denominator():
    rules = [
        {"id": "T_ON", "constraint": "maxv(CF001) <= 10",
         "trigger": "maxv(CF001) > 100", "severity": "error"},
        {"id": "T_ALWAYS", "constraint": "minv(CF001) >= 0",
         "severity": "warning"},
    ]
    cols = {"CF001": np.array([0.2, 0.3])}
    eng = RuleEngine(rules)
    d = eng.evaluate_detail(cols)
    assert d["skipped"] == 1 and d["total"] == 1 and d["score"] == 1.0
    assert [r["status"] for r in d["rules"]] == ["skipped", "passed"]
    assert eng.evaluate(cols) == []          # 被跳过的规则不产违规


# ---------------------------------------------------------------- 白名单安全

@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo pwned')",
    "open('x', 'w')",
    "CF001.__class__",
    "lambda: 1",
    "[v for v in CF001]",
    "CF001 if True else CF002",
    "within(x=CF001, lo=0, hi=1)",
    "FOO > 1",
    "CF001 >",
])
def test_unsafe_or_invalid_expression_rejected(expr):
    X = _build()
    with pytest.raises(RuleError):
        evaluate_constraint(expr, channel_cols(X, get_template("oxidation_fan")))
