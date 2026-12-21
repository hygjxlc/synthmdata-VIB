"""gen_bt_sim 五步 pipeline 端到端：VIB 同构闭环 + GEN-BT 单机组契约。

判据映射（与 scada_sim 同构）：
1. 单命令 → run() status="success" + posterior="pass"（clean 样本零 WARN）；
2. 结构锚点 → mode_tv ≤ 0.15 + 状态占比贴标定；
3. 物理规则 → clean 样本零违规（pipeline 内 _rule_gate 已硬门）；
4. 故障可辨识 → bearing_drift 触发 expected_hit，且漂移方向为**正**
   （回归：窗口末端回零会把 "愈合" 边沿报成负向漂移）；
5. 归档完整性 + 复现性 → EVT 三件 + audit 两件齐全、同 seed CSV 字节级一致。

慢测试：三次真实 pipeline（clean / bearing_drift / 复现），各含标定 + 生成 +
noisecheck 真调，整体约 1-2 分钟；缺标定源的环境自动 skip。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gen_bt_sim import ALGORITHM_VERSION            # noqa: E402
from gen_bt_sim.pipeline import run                 # noqa: E402
from gen_bt_sim.task import TaskConfig             # noqa: E402

REF = (Path(__file__).resolve().parents[2]
       / "sample_real_out" / "wind_gen_bt_004.parquet")

pytestmark = pytest.mark.skipif(
    not REF.is_file(), reason="需要真实标定源 sample_real_out/wind_gen_bt_004.parquet")

_DAYS = 10
_N = _DAYS * 1440
_BEARING_DRIFT = {
    "type": "bearing_drift", "severity": "mild", "target_unit": "01",
    "signal": "bearing_temp",
    "window": {"start_day": 3, "duration_days": 4},   # +3 ℃/天 × 4 天
}


def _task(out: Path, tid: str, **over) -> TaskConfig:
    data = {
        "task_id": tid, "config_ver": "1.0.0",
        "calibration": {"source": str(REF)},
        "synthesis": {"seed": 42},
        "operating": {"duration_days": _DAYS, "sample_interval_s": 60,
                      "start_time": "2024-01-01 00:00:00"},
        "output": {"root": str(out)},
    }
    data.update(over)
    return TaskConfig.model_validate(data)


def _load(p) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def test_clean_five_steps(tmp_path):
    """①–⑤ 全通：clean 样本 posterior=pass，EVT 三件 + audit 两件齐全。"""
    res = run(_task(tmp_path, "SYN-GENBT-20261125-901"))
    assert res["status"] == "success", res
    assert res["reject_reason"] is None
    steps = res["steps"]
    assert steps["posterior"] == "pass", steps
    assert steps["archive"] == "ok", steps

    art = res["artifacts"]
    for key in ("parquet", "schema", "descriptor", "run_json", "calib_json"):
        assert Path(art[key]).is_file(), key

    t = pq.read_table(art["parquet"])
    assert t.num_rows == _N
    assert t.column_names == ["fanId", "timestamp", "A1", "BP", "BS", "BT", "BU"]
    assert set(t.column("fanId").to_pylist()) == {12613}

    run_json = _load(art["run_json"])
    quality = run_json["quality"]["dist_alignment"]
    assert quality["mode_tv"] <= 0.15
    assert run_json["expected_findings"] == []
    assert run_json["quality"]["m6_pass_rate"] == 1.0

    # 维度② 语义拆分：m6_pass_rate = 规则加权通过率（physical.score），
    # noisecheck 判定另存 noisecheck_verdict，逐条明细存 physical_rules
    assert run_json["quality_schema_ver"] == "1.1"
    assert run_json["caliber_ver"].endswith("-B")
    pr = run_json["quality"]["physical_rules"]
    assert pr["score"] == 1.0
    assert pr["total"] == pr["passed"] == 10 and pr["violated"] == 0
    assert pr["raw_score"] == 1.0 and pr["exempted"] == 0
    assert pr["weights"] == {"error": 3.0, "warning": 1.0}
    assert len(pr["rules"]) == 10
    assert pr["rules_ver"] == "wind_gen_bt-v1"
    assert pr["rules_total"] == 10 and pr["rules_target"] == 50
    assert pr["rules_coverage"] == "10/50"
    assert all(r["status"] == "passed" and r["position"] is None
               for r in pr["rules"])
    assert all(r["action"] and r["scope"] and r["trigger"]
               for r in pr["rules"])
    assert run_json["quality"]["noisecheck_verdict"] == "pass"

    # 维度① 增量：KL / 自对比基线 / 阈值映射 0–1 分；维度③ 原料：值域包络
    da = run_json["quality"]["dist_alignment"]
    assert da["mode_kl"] >= 0.0
    assert "mode_tv" in da["baseline"]
    assert da["self_ratio"]["mode_tv"] >= 0.0
    assert "BP" in da["envelope_coverage"]
    assert "BT" in da["envelope_coverage"]
    assert all(0.0 <= v <= 1.0 for v in da["envelope_coverage"].values())
    sc = da["score"]
    assert "mode_tv" in sc["items"]
    assert sc["aggregate"] is not None and 0.0 <= sc["aggregate"] <= 1.0

    desc = _load(art["descriptor"])
    assert desc["generated_data_indicator"] == 1
    assert desc["algorithm"] == {"name": "wind_gen_bt_state_machine",
                                 "version": ALGORITHM_VERSION}
    assert desc["annotation_method"] and desc["annotator"]
    assert desc["label"] == []                     # clean：无故障标签

    # 档案完备性（archive_completeness）：algorithm 版本化 / quality 占位 /
    # calib.json 入 refs
    assert run_json["algorithm"] == {"name": "wind_gen_bt_state_machine",
                                     "version": ALGORITHM_VERSION}
    assert run_json["caliber_ver"]
    assert run_json["quality"]["training_usability"] is None
    out_root = Path(art["run_json"]).parents[2]
    calib_refs = [r for r in run_json["generated_refs"]
                  if r.endswith(".calib.json")]
    assert calib_refs and (out_root / calib_refs[0]).is_file()

    # 维度③ 原料：labels / value_envelope / 特征导出 / 切片 / 台账
    assert run_json["labels"]["source"] == "generated_condition"
    assert run_json["labels"]["label"] == []
    ve = run_json["value_envelope"]
    assert "BP" in ve and "BT" in ve and "A1" in ve
    assert ve["BT"]["real"] and ve["BT"]["synth"]["p50"]
    assert 0.0 <= ve["BT"]["coverage_in_real_p5_p95"] <= 1.0
    base = Path(art["run_json"]).parent
    for suffix in ("labels", "envelope", "sample_features", "slices"):
        p = base / f"{run_json['task_id']}.{suffix}.json"
        assert p.is_file(), f"缺维度③ 产物 {p.name}"
        assert any(r.endswith(p.name) for r in run_json["generated_refs"])
    sf = _load(base / f"{run_json['task_id']}.sample_features.json")
    assert sf["feature_spec"]["granularity"] == "day"
    assert sf["features"] and sf["features"][0]["features"]["n"] > 0
    sl = _load(base / f"{run_json['task_id']}.slices.json")
    assert len(sl["slices"]) == _DAYS and sl["segment_summary"]
    cm = out_root / "categories_manifest.json"
    assert cm.is_file()
    manifest = _load(cm)
    assert any(t["task_id"] == run_json["task_id"]
               for t in manifest["tasks"])


def test_bearing_drift_expected_hit(tmp_path):
    """轴承温升漂移：expected_hit，且残差趋势为正向（非 "愈合" 边沿）。"""
    res = run(_task(tmp_path, "SYN-GENBT-20261125-902", fault=_BEARING_DRIFT))
    assert res["status"] == "success", res
    steps = res["steps"]
    assert steps["posterior"] == "expected_hit", steps
    assert "fault=bearing_drift" in steps["synthesize"]

    run_json = _load(res["artifacts"]["run_json"])
    assert run_json["expected_findings"] == ["SCADA_CSV_DRIFT"]
    assert run_json["labels"]["is_anomaly"] is True
    assert "轴承温升漂移" in run_json["labels"]["label"][0]
    desc = _load(res["artifacts"]["descriptor"])
    assert desc["label"] == ["风电发电机-01#轴承温度通道-轴承温升漂移"]

    report = (Path(res["artifacts"]["run_json"]).parent / "validation"
              / "noisecheck_report.json")
    items = [it for f in _load(report)["files"] for it in f["items"]]
    drift = [it for it in items if it["check_id"] == "SCADA_CSV_DRIFT"]
    assert drift, items
    assert drift[0]["position"]["channel"] == "BT"
    assert drift[0]["value"] > 0.5, drift[0]     # 注入 +3 ℃/天 → 必须正向


def test_csv_byte_reproducible(tmp_path):
    """同 seed 两次生成 → CSV 字节级复现（EVT 与 audit 时间戳不参与比较）。"""
    a = run(_task(tmp_path / "a", "SYN-GENBT-20261125-903"))
    b = run(_task(tmp_path / "b", "SYN-GENBT-20261125-903"))
    pa = Path(a["artifacts"]["run_json"]).parent / "validation" / \
        "wind_gen_bt_SYN-GENBT-20261125-903.csv"
    pb = Path(b["artifacts"]["run_json"]).parent / "validation" / \
        "wind_gen_bt_SYN-GENBT-20261125-903.csv"
    assert pa.read_bytes() == pb.read_bytes()
