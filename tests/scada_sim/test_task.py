"""scada_sim task schema：字段校验 + task_id 格式 + 窗口/目标一致性。"""
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scada_sim.task import load_task  # noqa: E402


def _base() -> dict:
    return {
        "task_id": "SYN-SCADA-20260917-001",
        "config_ver": "Switch10-CFG-2026-09-17",
        "modality": "timeseries",
        "asset": {"template": "oxidation_fan", "units": ["11", "12", "13"],
                  "channels": ["current", "guide_vane"]},
        "fault": {"type": "wear", "severity": "mild", "target_unit": "11",
                  "signal": "current",
                  "window": {"start_day": 5.0, "duration_days": 10.0}},
        "operating": {"duration_days": 30, "sample_interval_s": 60,
                      "start_time": "2024-01-01 00:00:00"},
        "calibration": {"source": "sample_real_out/fan.parquet",
                        "fdl": "fdl_formats/thermal_dcs_oxidation_fan_csv.yaml",
                        "scale_mode": "phase_b"},
        "synthesis": {"seed": 42},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe"},
        "output": {"root": "synthetic"},
    }


def _write(tmp_path, **over) -> Path:
    data = _base()
    # 嵌套便捷覆盖：fault={"type": "sensor"} 浅合并进默认 fault
    if "fault" in over and isinstance(over["fault"], dict):
        merged = dict(data["fault"])
        merged.update(over["fault"])
        over = dict(over, fault=merged)
    data.update(over)
    p = tmp_path / "task.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p


def test_load_task_ok(tmp_path):
    task = load_task(_write(tmp_path))
    assert task.fault.type == "wear"
    assert task.fault.target_unit == "11"
    assert task.operating.duration_days == 30.0
    assert task.calibration.scale_mode == "phase_b"
    assert task.synthesis.seed == 42


def test_load_task_none_fault_no_window(tmp_path):
    """fault.type == none 时 window 可省略（默认无故障任务）。"""
    task = load_task(_write(tmp_path, fault={"type": "none", "window": None}))
    assert task.fault.type == "none"
    assert task.fault.window is None


def test_task_id_bad_format(tmp_path):
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, task_id="SYN-SCADA-2026-001"))


def test_window_missing_for_fault(tmp_path):
    """非 none 故障缺 window → ValidationError。"""
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, fault={"window": None}))


def test_window_exceeds_duration(tmp_path):
    """窗口结束超出运行时长 → ValidationError。"""
    with pytest.raises(ValidationError):
        load_task(_write(
            tmp_path,
            fault={"window": {"start_day": 25.0, "duration_days": 10.0}}))


def test_sensor_requires_subtype(tmp_path):
    """sensor 故障必填 sensor_subtype。"""
    with pytest.raises(ValidationError):
        load_task(_write(
            tmp_path,
            fault={"type": "sensor", "sensor_subtype": None,
                   "window": {"start_day": 1.0, "duration_days": 2.0}}))


def test_sensor_subtype_ok(tmp_path):
    task = load_task(_write(
        tmp_path,
        fault={"type": "sensor", "sensor_subtype": "drift",
               "window": {"start_day": 1.0, "duration_days": 2.0}}))
    assert task.fault.sensor_subtype == "drift"


def test_bad_severity_enum(tmp_path):
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, fault={"severity": "huge"}))


def test_bad_signal_enum(tmp_path):
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, fault={"signal": "voltage"}))


def test_target_unit_not_in_units(tmp_path):
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, fault={"target_unit": "99"}))


def test_duration_out_of_bounds(tmp_path):
    """运行时长约束 7 ≤ duration_days ≤ 180。"""
    with pytest.raises(ValidationError):
        load_task(_write(
            tmp_path,
            operating={"duration_days": 3},
            fault={"type": "none", "window": None}))
