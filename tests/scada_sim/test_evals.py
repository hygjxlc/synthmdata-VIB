"""scada_sim.evals 测试（线 C1）：4 件产物落盘 + 统计卡判定列语义。

受控数据策略：
- "合成"侧 = mini 参考相位 B 段回灌（统计完美对齐）→ 判定列全"通过"、无"超差"；
- 超差场景 = 11# CF 运行段叠加大幅白噪 → diff_std 超差 → sensor 类样本判定列
  显示"豁免（sensor 注入语义…）"而非"超差"（判定列无"超差"字样）。
"""
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scada_sim.calibrate import _states_of          # noqa: E402
from scada_sim.evals import render_evals            # noqa: E402
from scada_sim.task import TaskConfig               # noqa: E402

UNITS = ("11", "12", "13")
_ARTIFACTS = {"eval_timeseries", "eval_state_ribbon", "eval_distribution",
              "stats_card"}


def _ref_matrix(mini_parquet, calib) -> np.ndarray:
    """mini 参考相位 B 段 → n×6（units × [current, guide_vane] 交错列序）。"""
    t = pq.read_table(mini_parquet)
    names = list(t.column_names)

    def col(pat: str) -> np.ndarray:
        for i, nm in enumerate(names):
            if re.search(pat, nm):
                return np.asarray(t.column(i).to_numpy(zero_copy_only=False),
                                  dtype=np.float64)
        raise AssertionError(f"缺列 {pat!r}: {names}")

    cols = []
    for u in UNITS:
        cols.append(col(rf"HTG{u}CF001")[calib.phase_b_start:])
        cols.append(col(rf"HTG{u}CG001")[calib.phase_b_start:])
    return np.column_stack(cols)


def _task(mini_parquet, tmp_path, fault_type="none") -> TaskConfig:
    fault = {"type": fault_type, "severity": "mild"}
    if fault_type == "sensor":
        fault |= {"target_unit": "11", "signal": "current",
                  "sensor_subtype": "spike",
                  "window": {"start_day": 1, "duration_days": 2}}
    return TaskConfig.model_validate({
        "task_id": "SYN-SCADA-20260917-921", "config_ver": "test",
        "calibration": {"source": str(mini_parquet)},
        "synthesis": {"seed": 42},
        "fault": fault,
        "output": {"root": str(tmp_path)},
    })


def test_render_evals_artifacts_and_card(calib, mini_parquet, tmp_path):
    """4 件产物落盘非空；受控数据判定列无"超差"。"""
    X = _ref_matrix(mini_parquet, calib)
    states = {u: _states_of(X[:, 2 * i]) for i, u in enumerate(UNITS)}
    out = render_evals(calib, X, states, None,
                       _task(mini_parquet, tmp_path), tmp_path / "evals")
    assert set(out) == _ARTIFACTS
    for p in out.values():
        fp = Path(p)
        assert fp.exists() and fp.stat().st_size > 0, f"空产物 {fp}"
    card = Path(out["stats_card"]).read_text(encoding="utf-8")
    assert "超差" not in card
    assert "通过" in card


def test_stats_card_sensor_exemption(calib, mini_parquet, tmp_path):
    """sensor 类样本：diff_std 超差 → 判定列标"豁免"且无"超差"字样。"""
    X = _ref_matrix(mini_parquet, calib)
    rng = np.random.default_rng(3)
    cf = X[:, 0]                                     # 11# CF
    run = cf > 100.0
    ds_ref = max(float(calib.units["11"].diff_std), 1.0)
    X[run, 0] = cf[run] + rng.normal(0.0, 6.0 * ds_ref, int(run.sum()))
    states = {u: _states_of(X[:, 2 * i]) for i, u in enumerate(UNITS)}
    out = render_evals(calib, X, states, None,
                       _task(mini_parquet, tmp_path, fault_type="sensor"),
                       tmp_path / "evals2")
    card = Path(out["stats_card"]).read_text(encoding="utf-8")
    assert "豁免" in card                             # 超差项被豁免标注
    assert "超差" not in card                         # 判定列无"超差"字样
