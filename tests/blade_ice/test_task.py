"""blade_ice task schema：fault type 仅 ice。"""
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from blade_ice.task import load_task


def _write(tmp_path, **over):
    data = {
        "task_id": "SYN-AUD-20260916-002",
        "config_ver": "Switch10-CFG-2026-09-16",
        "modality": "audio",
        "turbine": {"blades": 3, "rotor_rpm": 26},
        "fault": {"type": "ice", "severity": "mild"},
        "operating": {"sample_rate_hz": 44100, "duration_s": 30},
        "calibration": {"source": "x.wav", "fdl": "x.yaml"},
        "synthesis": {"seed": 42, "snr_db": 13, "harmonics": 3,
                      "modulation_depth": 0.98},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe"},
        "output": {"root": "synthetic"},
    }
    data.update(over)
    p = tmp_path / "task.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p


def test_load_task_ice_ok(tmp_path):
    task = load_task(_write(tmp_path))
    assert task.fault.type == "ice"
    assert task.synthesis.modulation_depth == 0.98


def test_fault_type_crack_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, fault={"type": "crack"}))


def test_modulation_depth_bounds(tmp_path):
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, synthesis={
            "seed": 42, "snr_db": 13, "harmonics": 3,
            "modulation_depth": 1.5}))
