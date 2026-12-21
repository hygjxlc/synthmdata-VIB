"""scada_sim.validate：双通过模式四象限 + 报告解析边界（假报告 JSON，不真调 CLI）。

mode 语义（设计 §8）：
- clean（expected==[]）：全 CSV 条目 verdict==pass → "pass"，否则 "rejected"；
- sensor（expected 非空）：检出项集合 H == expected 中 SCADA_ 前缀项 → "expected_hit"，
  缺项/意外项均 "rejected"。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scada_sim import validate  # noqa: E402
from scada_sim.task import TaskConfig  # noqa: E402

TASK_ID = "SYN-SCADA-20260917-001"
CSV_NAME = f"thermal_dcs_oxidation_fan_{TASK_ID}.csv"


def _task() -> TaskConfig:
    return TaskConfig.model_validate({
        "task_id": TASK_ID,
        "config_ver": "1.0.0",
        "calibration": {"source": "ref.parquet"},
        "synthesis": {"seed": 42},
    })


def _entry(name: str, verdict: str, items=()) -> dict:
    """报告 files[] 条目（items 只含 warn/fail 的 CheckItem 子集字段）。"""
    return {"file": name, "modality": "SCADA", "verdict": verdict,
            "sampled": False,
            "checker_version": "csv_scada@thermal_dcs_oxidation_fan_csv",
            "checked_at": "2026-09-17T00:00:00+00:00",
            "items": [{"check_id": cid, "level": "warn", "metric": "m",
                       "value": 1.0, "threshold": None, "position": None,
                       "disposal": "clean", "message": "", "name_zh": ""}
                      for cid in items]}


def _report(tmp_path: Path, files: list[dict]) -> Path:
    p = tmp_path / "noisecheck_report.json"
    p.write_text(json.dumps({
        "directory": str(tmp_path), "generated_at": "2026-09-17T00:00:00+00:00",
        "checked": len(files), "files": files, "unsupported": [], "errors": []},
        ensure_ascii=False), encoding="utf-8")
    return p


def test_clean_pass(tmp_path):
    rp = _report(tmp_path, [_entry(CSV_NAME, "pass")])
    mode, det = validate.evaluate(rp, _task(), [])
    assert mode == "pass"
    assert det["detected"] == [] and det["expected"] == []
    assert det["verdict"] == "pass"


def test_clean_warning_rejected(tmp_path):
    """clean 样本出现任何检出（verdict=warning）→ 拒样。"""
    rp = _report(tmp_path, [_entry(CSV_NAME, "warning", ["SCADA_CSV_FREEZE"])])
    mode, det = validate.evaluate(rp, _task(), [])
    assert mode == "rejected"
    assert det["detected"] == ["SCADA_CSV_FREEZE"]


def test_clean_fail_rejected(tmp_path):
    rp = _report(tmp_path, [_entry(CSV_NAME, "fail", ["SCADA_CSV_PARSE"])])
    mode, _ = validate.evaluate(rp, _task(), [])
    assert mode == "rejected"


def test_sensor_expected_hit(tmp_path):
    rp = _report(tmp_path, [_entry(CSV_NAME, "warning", ["SCADA_CSV_FREEZE"])])
    mode, det = validate.evaluate(rp, _task(), ["SCADA_CSV_FREEZE"])
    assert mode == "expected_hit"
    assert det["detected"] == det["expected"] == ["SCADA_CSV_FREEZE"]


def test_sensor_mixed_expected_only_scada_compared(tmp_path):
    """expected 混排 M6 规则 id：仅 SCADA_ 前缀项参与比对（设计 §7.3）。"""
    rp = _report(tmp_path, [_entry(CSV_NAME, "warning", ["SCADA_CSV_RANGE"])])
    mode, det = validate.evaluate(
        rp, _task(), ["SCADA_CSV_RANGE", "RANGE_DCS_FAN_CURRENT"])
    assert mode == "expected_hit"
    assert det["expected"] == ["SCADA_CSV_RANGE"]


def test_sensor_missing_item_rejected(tmp_path):
    rp = _report(tmp_path, [_entry(CSV_NAME, "warning", [])])
    mode, det = validate.evaluate(rp, _task(), ["SCADA_CSV_FREEZE"])
    assert mode == "rejected"
    assert det["detected"] == [] and det["expected"] == ["SCADA_CSV_FREEZE"]


def test_sensor_unexpected_item_rejected(tmp_path):
    """意外项（多于 expected）同样拒样：H == expected 严格相等。"""
    rp = _report(tmp_path, [_entry(CSV_NAME, "warning",
                                   ["SCADA_CSV_FREEZE", "SCADA_CSV_SPIKE"])])
    mode, _ = validate.evaluate(rp, _task(), ["SCADA_CSV_FREEZE"])
    assert mode == "rejected"


def test_report_without_csv_entry_raises(tmp_path):
    """报告未覆盖 CSV（产物未过闸门）→ ValueError。"""
    rp = _report(tmp_path, [_entry("other.wav", "pass")])
    with pytest.raises(ValueError):
        validate.evaluate(rp, _task(), [])


def test_prefers_task_specific_copy(tmp_path):
    """同目录多 CSV：优先 task_id 命中的副本（其余条目不影响判定）。"""
    rp = _report(tmp_path, [
        _entry("legacy_other.csv", "fail", ["SCADA_CSV_PARSE"]),
        _entry(CSV_NAME, "pass"),
    ])
    mode, det = validate.evaluate(rp, _task(), [])
    assert mode == "pass"
    assert det["files"] == [CSV_NAME]
