"""判据 1 的 CLI 口径：python -m blade_ice run --task 退出码 0。"""
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
REAL_WAV = ROOT / "sample_real_out" / "叶片结冰1.wav"


def test_cli_exit_code_zero(tmp_path):
    task_yaml = tmp_path / "task.yaml"
    task_yaml.write_text(yaml.safe_dump({
        "task_id": "SYN-AUD-20260916-002",
        "config_ver": "Switch10-CFG-2026-09-16",
        "modality": "audio",
        "turbine": {"blades": 3, "rotor_rpm": 26},
        "fault": {"type": "ice"},
        "operating": {"sample_rate_hz": 44100, "duration_s": 30},
        "calibration": {"source": str(REAL_WAV),
                        "fdl": str(ROOT / "fdl_formats"
                                   / "wind_turbine_acoustic_wav.yaml")},
        "synthesis": {"seed": 42, "snr_db": 13, "harmonics": 3,
                      "modulation_depth": 0.98},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe"},
        "output": {"root": str(tmp_path / "synthetic")},
    }, allow_unicode=True), encoding="utf-8")
    proc = subprocess.run(
        [str(PY), "-m", "blade_ice", "run", "--task", str(task_yaml)],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=600)
    assert proc.returncode == 0, f"stderr: {proc.stderr[-800:]}"
