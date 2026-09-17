"""写回：合成波形 → PCM16 WAV（wave 标准库，RIFF 头无时间戳 → 字节级确定性复现）。

与 synthm 振动写回的关键差异：无需 _anchor_ms 锚定（WAV 头无时间戳字段），
同 seed 同波形两次写回逐字节一致天然成立（验收 5 复现性）。
"""
from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np

WAV_FDL = "fdl_formats/wind_turbine_acoustic_wav.yaml"  # 写回目标格式


def encode_wav(waveform: np.ndarray, sample_rate_hz: int) -> bytes:
    """float [-1,1] → PCM16 单声道 RIFF 字节（round + clip）。"""
    raw = np.round(np.clip(np.asarray(waveform, dtype=np.float64),
                           -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate_hz))
        w.writeframes(raw.tobytes())
    return buf.getvalue()


def write_wav(waveform: np.ndarray, sample_rate_hz: int,
              out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(encode_wav(waveform, sample_rate_hz))
    return p


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """PCM16 读回：归一化 float64 + 采样率（roundtrip 对拍）。"""
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
        sr = w.getframerate()
        n_ch = w.getnchannels()
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch)[:, 0]
    return arr, sr


def roundtrip_check(wav_path: str | Path,
                    waveform: np.ndarray) -> tuple[bool, float]:
    """写回后读回：PCM16 量化重建值 vs 原始值，容差半 LSB。"""
    arr, _ = read_wav(wav_path)
    expected = np.round(np.clip(np.asarray(waveform, dtype=np.float64),
                                -1.0, 1.0) * 32767.0) / 32767.0
    diff = float(np.max(np.abs(arr - expected)))
    return diff <= 0.5 / 32767.0, diff
