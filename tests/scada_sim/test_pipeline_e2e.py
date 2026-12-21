"""scada_sim 五步 pipeline 端到端：六判据（设计 §10）真实参考数据集成验证。

判据映射：
1. 单命令 → run() status="success"（CLI exitcode 语义）+ posterior=pass；
2. 结构锚点 → mode_tv ≤ 0.15 + 各台 run_len_p50 ∈ 实测 [p10, p90]；
3. 统计对齐 → run_mean ±2% / diff_std ±30% / vane_p50 ±5% / low_p50 ±20%；
4. 物理规则 → RuleEngine 直跑归档 Parquet 零违反（clean 样本，独立复验）；
5. 故障可辨识 → sensor(freeze) expected_hit + 产出留痕；
6. 归档完整性 + 复现性 → EVT 三件 + audit 齐全、同 seed CSV 字节级复现、
   Parquet 8 列。

慢测试：两次真实 pipeline（clean / freeze），各含标定 + 生成 + noisecheck 真调，
整体约 2-4 分钟；无真实参考数据的环境自动 skip。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scada_sim import faults, ALGORITHM_VERSION           # noqa: E402
from scada_sim.calibrate import calibrate             # noqa: E402
from scada_sim.physics_rules import rule_violations   # noqa: E402
from scada_sim.pipeline import run                    # noqa: E402
from scada_sim.signals import synthesize_clean        # noqa: E402
from scada_sim.state_machine import (expand_states,   # noqa: E402
                                     sample_episodes)
from scada_sim.task import TaskConfig                 # noqa: E402
from scada_sim.template import get_template           # noqa: E402
from scada_sim.writeback import build_timestamps, write_csv  # noqa: E402

REF = (Path(__file__).resolve().parents[2]
       / "samples" / "thermal_dcs_oxidation_fan_csv.parquet")

pytestmark = pytest.mark.skipif(
    not Path(REF).is_file(), reason="需要真实参考 Parquet samples/thermal_dcs_oxidation_fan_csv.parquet")

_CLEAN_ID = "SYN-SCADA-20260917-911"
_FREEZE_ID = "SYN-SCADA-20260917-912"
_REPRO_ID = "SYN-SCADA-20260917-913"
_FREEZE_FAULT = {
    "type": "sensor", "severity": "mild", "target_unit": "11",
    "signal": "current", "sensor_subtype": "freeze",
    "window": {"start_day": 5, "duration_days": 3},
}


def _task(out, tid: str, **over) -> TaskConfig:
    data = {
        "task_id": tid, "config_ver": "1.0.0",
        "calibration": {"source": "samples/thermal_dcs_oxidation_fan_csv.parquet"},
        "synthesis": {"seed": 42},
        "output": {"root": str(out)},
        "operating": {"duration_days": 30, "sample_interval_s": 60,
                      "start_time": "2026-01-01 00:00:00"},
    }
    data.update(over)
    return TaskConfig.model_validate(data)


def _run_json(res: dict) -> dict:
    return json.loads(
        Path(res["artifacts"]["run_json"]).read_text(encoding="utf-8"))


def _calib_json(res: dict) -> dict:
    return json.loads(
        Path(res["artifacts"]["calib_json"]).read_text(encoding="utf-8"))


def _generate_csv_bytes(task: TaskConfig, calib, path: Path) -> bytes:
    """复刻 pipeline 生成+写回链路（判据 6 复现性：两次调用字节一致）。"""
    tpl = get_template(task.asset.template)
    n = int(round(task.operating.duration_days * 86400.0
                  / task.operating.sample_interval_s))
    rng = np.random.default_rng(task.synthesis.seed)
    episodes = sample_episodes(calib.regimes, n, rng)
    states = expand_states(episodes, tpl.units, n)
    X = synthesize_clean(calib, tpl, states, n, rng)
    X2, _ = faults.inject(task, calib, tpl, X, states, rng)
    ts = build_timestamps(task.operating.start_time, n,
                          task.operating.sample_interval_s)
    write_csv(X2, ts, tpl, calib.probe, path)
    return path.read_bytes()


def _archived_cols(parquet_path) -> dict[str, np.ndarray]:
    """归档 Parquet → 规则通道字典（列名正则，独立于内存矩阵的复验路径）。"""
    t = pq.read_table(parquet_path)
    names = list(t.column_names)

    def col_of(pat: str) -> np.ndarray:
        for i, nm in enumerate(names):
            if re.search(pat, nm):
                return np.asarray(t.column(i).to_numpy(zero_copy_only=False),
                                  dtype=np.float64)
        raise AssertionError(f"Parquet 缺列模式 {pat!r}: {names}")

    tpl = get_template("oxidation_fan")
    cols: dict[str, np.ndarray] = {}
    for i, u in enumerate(tpl.units):
        cols[f"CF{i + 1:03d}"] = col_of(rf"HTG{u}CF001")
        cols[f"CG{i + 1:03d}"] = col_of(rf"HTG{u}CG001")
    return cols


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def clean_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("e2e_clean")
    return run(_task(out, _CLEAN_ID))


@pytest.fixture(scope="module")
def freeze_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("e2e_freeze")
    return run(_task(out, _FREEZE_ID, fault=_FREEZE_FAULT))


# ---------------------------------------------------------------- 判据 1

def test_c1_single_command_success(clean_run):
    """一次 run() 全链路成功（CLI exitcode=0 语义）+ 后验 pass。"""
    assert clean_run["status"] == "success"
    assert clean_run["steps"]["posterior"] == "pass"
    assert clean_run["steps"]["archive"] == "ok"


# ---------------------------------------------------------------- 判据 2

def test_c2_structure_anchor(clean_run):
    """联合模式 TV ≤ 0.15 + 各台 RUN 段长中位 ∈ 实测 [p10, p90]。"""
    a = _run_json(clean_run)["quality"]["dist_alignment"]
    assert a["mode_tv"] <= 0.15
    band = _calib_json(clean_run)["reference_stats"]["run_len_p"]
    for u, p50 in a["run_len_p50"].items():
        if p50 is None:
            continue
        assert band[u][0] <= p50 <= band[u][-1], f"{u}# 段长中位越界"


# ---------------------------------------------------------------- 判据 3

def test_c3_distribution_alignment(clean_run):
    """RUN 均值 ±2% / diff_std ±30% / 导叶 p50 ±5% / 低值段 p50 ±20%。"""
    a = _run_json(clean_run)["quality"]["dist_alignment"]
    assert a["run_mean_relerr_max"] < 0.02
    assert a["diff_std_relerr_max"] < 0.30
    assert a["vane_p50_relerr_max"] < 0.05
    assert a["low_p50_relerr_max"] < 0.20


# ---------------------------------------------------------------- 判据 4

def test_c4_physics_rules_zero_violation(clean_run):
    """RuleEngine 直跑归档 Parquet：clean 样本 9 条规则零违反。"""
    cols = _archived_cols(clean_run["artifacts"]["parquet"])
    assert rule_violations(cols) == []


# ---------------------------------------------------------------- 判据 5

def test_c5_fault_detectable(freeze_run):
    """sensor(freeze) 样本：检出集合 == 预期 → expected_hit（异常是设计语义）。"""
    assert freeze_run["status"] == "success"
    assert freeze_run["steps"]["posterior"] == "expected_hit"
    assert "SCADA_CSV_FREEZE" in _run_json(freeze_run)["expected_findings"]


# ---------------------------------------------------------------- 判据 6

def test_c6_archive_integrity(clean_run):
    """EVT 三件（parquet/schema/descriptor）+ audit（run/calib/validation）+ 8 列。"""
    art = clean_run["artifacts"]
    for key in ("parquet", "schema", "descriptor", "run_json", "calib_json"):
        assert Path(art[key]).exists(), f"缺件 {key}"
    task_dir = Path(art["run_json"]).parent.parent
    assert (task_dir / "audit" / "validation"
            / "noisecheck_report.json").exists()
    t = pq.read_table(art["parquet"])
    assert t.num_columns == 8                       # FDL 声明 8 列（含时间/段号）
    assert len(t) == 43200                          # 30 天 × 1440
    desc = json.loads(Path(art["descriptor"]).read_text(encoding="utf-8"))
    assert desc["generated_data_indicator"] == 1
    assert desc["algorithm"] == {"name": "scada_state_machine",
                                 "version": ALGORITHM_VERSION}

    # 档案完备性（archive_completeness）：algorithm 版本化 / quality 占位 /
    # calib.json 入 refs / sample_ref 可达
    rj = _run_json(clean_run)
    assert rj["algorithm"] == {"name": "scada_state_machine",
                               "version": ALGORITHM_VERSION}
    assert rj["caliber_ver"]
    assert rj["quality_schema_ver"] == "1.1"
    assert rj["quality"]["training_usability"] is None

    # 维度② 物理一致性：逐条求值明细 + 严重度加权通过率 + noisecheck 语义分离
    q = rj["quality"]
    pr = q["physical_rules"]
    assert q["m6_pass_rate"] == 1.0
    assert pr["score"] == 1.0 and pr["total"] == 9 and pr["violated"] == 0
    assert pr["raw_score"] == 1.0 and pr["exempted"] == 0
    assert pr["weights"] == {"error": 3.0, "warning": 1.0}
    assert len(pr["rules"]) == 9
    assert pr["rules_ver"] == "oxidation_fan-v1"
    assert pr["rules_total"] == 9 and pr["rules_target"] == 50
    assert pr["rules_coverage"] == "9/50"
    assert all(r["status"] == "passed" and r["position"] is None
               for r in pr["rules"])
    assert all(r["action"] and r["scope"] and r["trigger"]
               for r in pr["rules"])
    assert q["noisecheck_verdict"] == "pass"

    # 维度① 残留：KL / 自对比基线 / 阈值映射 0–1 分
    da = q["dist_alignment"]
    assert da["mode_kl"] >= 0.0 and da["run_hist_kl_max"] >= 0.0
    assert da["baseline"] and da["self_ratio"]
    sc = da["score"]
    assert 0.0 <= sc["aggregate"] <= 1.0 and sc["items"]

    # 维度③ 原料：值域包络覆盖度 + package 产物（labels/envelope/features/slices/台账）
    assert da["envelope_coverage"]["11"]["cf"] > 0.0
    out_root = Path(art["run_json"]).parents[2]
    calib_refs = [r for r in rj["generated_refs"] if r.endswith(".calib.json")]
    assert calib_refs and (out_root / calib_refs[0]).is_file()
    repo_root = Path(__file__).resolve().parents[2]
    assert (repo_root / rj["input_samples"]["sample_ref"]).is_file()

    # 维度③ 原料：labels / value_envelope / 样本级特征导出 / 切片清单 / 台账
    assert rj["labels"]["source"] == "generated_condition"
    assert rj["labels"]["label"] == [] and rj["labels"]["is_anomaly"] is False
    assert desc["annotation_method"] and desc["annotator"]
    assert desc["label"] == []
    ve = rj["value_envelope"]
    assert "11.current" in ve and "11.guide_vane" in ve
    assert ve["11.current"]["real"] and ve["11.current"]["synth"]["p50"]
    assert 0.0 <= ve["11.current"]["coverage_in_real_p5_p95"] <= 1.0
    base = Path(art["run_json"]).parent
    for suffix in ("labels", "envelope", "sample_features", "slices"):
        p = base / f"{rj['task_id']}.{suffix}.json"
        assert p.is_file(), f"缺维度③ 产物 {p.name}"
        assert any(r.endswith(p.name) for r in rj["generated_refs"])
    sf = json.loads((base / f"{rj['task_id']}.sample_features.json")
                    .read_text(encoding="utf-8"))
    assert sf["feature_spec"]["granularity"] == "day"
    assert sf["feature_spec"]["features"]
    assert sf["features"] and sf["features"][0]["features"]["n"] > 0
    sl = json.loads((base / f"{rj['task_id']}.slices.json")
                    .read_text(encoding="utf-8"))
    assert len(sl["slices"]) == 30 and sl["segment_summary"]["11"]
    cm = out_root / "categories_manifest.json"
    assert cm.is_file()
    manifest = json.loads(cm.read_text(encoding="utf-8"))
    assert any(t["task_id"] == rj["task_id"] for t in manifest["tasks"])
    assert "none" in manifest["categories"]["fault_types"]


def test_c6_csv_reproducible_same_seed(tmp_path):
    """同 seed 两次生成+写回 → CSV 字节级一致（判据 6 确定性）。"""
    task = _task(tmp_path, _REPRO_ID)
    calib = calibrate(REF)                          # 一次标定复用（省时）
    b1 = _generate_csv_bytes(task, calib, tmp_path / "a.csv")
    b2 = _generate_csv_bytes(task, calib, tmp_path / "b.csv")
    assert b1 == b2
