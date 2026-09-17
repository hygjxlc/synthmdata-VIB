"""blade_crack task schema：字段校验 + task_id 格式。"""
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from blade_crack.task import load_task, TaskConfig


def _write(tmp_path, **over):
    data = {
        "task_id": "SYN-AUD-20260916-001",
        "config_ver": "Switch10-CFG-2026-09-16",
        "modality": "audio",
        "turbine": {"blades": 3, "rotor_rpm": 26},
        "fault": {"type": "crack", "severity": "mild"},
        "operating": {"sample_rate_hz": 44100, "duration_s": 30},
        "calibration": {"source": "sample_real_out/叶片开裂1.wav",
                        "fdl": "fdl_formats/wind_turbine_acoustic_wav.yaml"},
        "synthesis": {"seed": 42, "snr_db": 11, "harmonics": 3},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe"},
        "output": {"root": "synthetic"},
    }
    data.update(over)
    p = tmp_path / "task.yaml"
    import yaml
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p


def test_load_task_ok(tmp_path):
    task = load_task(_write(tmp_path))
    assert task.turbine.blades == 3
    assert task.operating.sample_rate_hz == 44100
    assert task.synthesis.snr_db == 11.0


def test_task_id_bad_format(tmp_path):
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, task_id="SYN-XX-2026-001"))


def test_fault_type_only_crack(tmp_path):
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, fault={"type": "ice", "severity": "mild"}))
