"""task.py：schema 校验（缺必填 / 枚举越界 / task_id 格式 / 合法加载）。"""
import pytest
import yaml

from synthm.task import load_task


def _dump(tmp_path, overrides=None):
    data = {
        "task_id": "SYN-VIB-20260916-001",
        "config_ver": "Switch10-CFG-2026-09-16",
        "modality": "vibration",
        "bearing": {"n_balls": 9, "ball_diameter_mm": 7.94,
                    "pitch_diameter_mm": 39.04, "contact_angle_deg": 0.0},
        "fault": {"location": "outer_race", "severity_mm": 0.18},
        "operating": {"shaft_rpm": 1797, "sample_rate_hz": 12000,
                      "duration_s": 10},
        "calibration": {"source": "sample_real_out/cwru_bearing_mat.parquet",
                        "fdl": "fdl_formats/cwru_bearing_mat.yaml"},
        "synthesis": {"seed": 42, "jitter_pct": 0.5, "snr_db": 8,
                      "harmonics": 3},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe",
                      "cli": "noisecheck/app/cli/noise_check.py"},
        "output": {"root": "synthetic"},
    }
    if overrides:
        data.update(overrides)
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def test_load_valid_task(tmp_path):
    t = load_task(_dump(tmp_path))
    assert t.task_id == "SYN-VIB-20260916-001"
    assert t.bearing.pitch_diameter_mm == 39.04
    assert t.fault.location == "outer_race"


def test_missing_required_field_raises(tmp_path):
    with pytest.raises(Exception):
        load_task(_dump(tmp_path, {"operating": {"shaft_rpm": 1797}}))


def test_enum_out_of_range_raises(tmp_path):
    data = yaml.safe_load(_dump(tmp_path).read_text(encoding="utf-8"))
    data["fault"]["location"] = "cage"
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(Exception):
        load_task(p)


def test_task_id_format_raises(tmp_path):
    with pytest.raises(Exception):
        load_task(_dump(tmp_path, {"task_id": "bad-id"}))
