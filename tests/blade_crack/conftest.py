"""blade_crack 测试共享 fixture：已知参数标定 WAV + 任务构造。"""
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from blade_crack.task import TaskConfig  # noqa: E402

FS = 44100
IMPACT_HZ = 11.4        # 冲击重复率设计锚点（V52 特征，0.088s 间隔）
RESONANCE_HZ = 75.4     # 标定共振主峰
DUR_S = 10              # 单元测试时长（30s 全时长仅验收测试用）


def _impact_wav_samples(fs: int, dur_s: float, seed: int = 7) -> np.ndarray:
    """确定性标定信号：11.4Hz 冲击串（75.4Hz 指数衰减正弦，β=2π·fn·0.4）
    + per-impact 随机载波相位 + 重尾幅度（弱冲击上限 0.05）+ 白噪声 σ=0.02；
    信号峰值锚定 0.90（对标真实源满幅，写 WAV 无削波）。

    与 synthesize._impact_train 同构但独立实现；β 更大（0.4 vs 0.25）→ 振铃
    支撑约 2140 样本 < 冲击周期 3871 → 低能量帧不含残留振铃，
    background_shape 近似平坦（白噪声背景设计）。"""
    rng = np.random.RandomState(seed)
    n = int(fs * dur_s)
    x = np.zeros(n, dtype=np.float64)
    period = 1.0 / IMPACT_HZ
    beta = 2.0 * np.pi * RESONANCE_HZ * 0.4
    support = int(np.ceil(9.21 / beta * fs))   # e^{-βτ}=1e-4 支撑
    t = np.arange(support) / float(fs)
    tail = np.exp(-beta * t)
    t0 = 0.0
    while t0 < dur_s - 0.001:
        k = int(round(t0 * fs))
        if rng.uniform() < 0.70:
            amp = rng.uniform(0.8, 1.2)
        else:
            amp = rng.uniform(0.0, 0.05)
        phi = rng.uniform(0.0, 2.0 * np.pi)
        kernel = tail * np.sin(2.0 * np.pi * RESONANCE_HZ * t + phi)
        end = min(k + support, n)
        x[k:end] += amp * kernel[:end - k]
        t0 += period
    x = x / float(np.max(np.abs(x))) * 0.90   # 峰值锚定（写 WAV 无削波）
    return x + rng.normal(0.0, 0.02, n)


@pytest.fixture
def calib_wav(tmp_path) -> Path:
    """写 PCM16 标定 WAV 到 tmp，返回路径。"""
    x = _impact_wav_samples(FS, DUR_S)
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
    from blade_crack.calibrate import calibrate
    return calibrate(calib_wav, FS)


@pytest.fixture
def task(calib_wav, tmp_path) -> TaskConfig:
    data = {
        "task_id": "SYN-AUD-20260916-001",
        "config_ver": "Switch10-CFG-2026-09-16",
        "modality": "audio",
        "turbine": {"blades": 3, "rotor_rpm": 26},
        "fault": {"type": "crack", "severity": "mild"},
        "operating": {"sample_rate_hz": FS, "duration_s": DUR_S},
        "calibration": {"source": str(calib_wav), "fdl": "x.yaml"},
        "synthesis": {"seed": 42, "snr_db": 11, "harmonics": 3},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe"},
        "output": {"root": str(tmp_path / "synthetic")},
    }
    return TaskConfig.model_validate(data)
