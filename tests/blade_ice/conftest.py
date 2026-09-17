"""blade_ice 测试共享 fixture：已知参数标定 WAV + 任务构造。"""
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from blade_ice.task import TaskConfig  # noqa: E402

FS = 44100
HARMONICS_HZ = (172.3, 501.0, 2008.0)   # 标定谐波族
WEIGHTS = (1.0, 0.12, 0.06)              # 谐波权重（crest 控制）
DUR_S = 10


def _harmonic_wav_samples(fs: int, dur_s: float, seed: int = 7) -> np.ndarray:
    """确定性标定信号：谐波族 + 白噪声 σ=0.05（独立实现，不依赖 synthesize）。"""
    rng = np.random.RandomState(seed)
    n = int(fs * dur_s)
    t = np.arange(n) / float(fs)
    x = np.zeros(n, dtype=np.float64)
    for f, w in zip(HARMONICS_HZ, WEIGHTS):
        x += w * np.sin(2.0 * np.pi * f * t)
    return x + rng.normal(0.0, 0.05, n)


@pytest.fixture
def calib_wav(tmp_path) -> Path:
    x = _harmonic_wav_samples(FS, DUR_S)
    p = tmp_path / "calib.wav"
    raw = np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(FS)
        w.writeframes(raw.tobytes())
    return p


@pytest.fixture
def calib_params(calib_wav):
    from blade_ice.calibrate import calibrate
    return calibrate(calib_wav, FS)


@pytest.fixture
def task(calib_wav, tmp_path) -> TaskConfig:
    data = {
        "task_id": "SYN-AUD-20260916-002",
        "config_ver": "Switch10-CFG-2026-09-16",
        "modality": "audio",
        "turbine": {"blades": 3, "rotor_rpm": 26},
        "fault": {"type": "ice", "severity": "mild"},
        "operating": {"sample_rate_hz": FS, "duration_s": DUR_S},
        "calibration": {"source": str(calib_wav), "fdl": "x.yaml"},
        "synthesis": {"seed": 42, "snr_db": 13, "harmonics": 3,
                      "modulation_depth": 0.98},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe"},
        "output": {"root": str(tmp_path / "synthetic")},
    }
    return TaskConfig.model_validate(data)
