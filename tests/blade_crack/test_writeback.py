"""blade_crack writeback：PCM16 WAV 写回 + roundtrip（RIFF 头无时间戳 → 字节级复现）。"""
import wave
from pathlib import Path

import numpy as np

from blade_crack.writeback import (encode_wav, read_wav, roundtrip_check,
                                   write_wav)

FS = 44100
_LSB = 1.0 / 32767.0


def _write_tmp(data: bytes, tmp_path) -> Path:
    p = tmp_path / "t.wav"
    p.write_bytes(data)
    return p


def test_encode_wav_roundtrip(tmp_path):
    """encode → wave 读回：采样一致（±1/2 LSB）。"""
    rng = np.random.RandomState(0)
    x = rng.normal(0.0, 0.1, 8000)
    data = encode_wav(x, FS)
    arr, sr = read_wav(_write_tmp(data, tmp_path))
    assert sr == FS
    assert len(arr) == len(x)
    assert float(np.max(np.abs(arr - x))) <= 0.5 * _LSB + 1e-9


def test_encode_wav_clips_out_of_range(tmp_path):
    """超界样本裁剪到 ±1.0（PCM16 满量程，不产生环绕失真）。"""
    x = np.array([-1.5, -1.0, 0.0, 0.5, 1.0, 2.0])
    data = encode_wav(x, FS)
    with wave.open(str(_write_tmp(data, tmp_path)), "rb") as w:
        raw = np.frombuffer(w.readframes(6), dtype="<i2").astype(np.float64)
    expected = np.clip(x, -1.0, 1.0) * 32767.0
    assert np.allclose(raw, np.round(expected), atol=0.5)


def test_write_wav_bytes_deterministic(tmp_path):
    """同波形两次写回字节一致（无墙钟字段 → 复现性）。"""
    x = np.linspace(-0.9, 0.9, 10000)
    p1 = write_wav(x, FS, tmp_path / "a.wav")
    p2 = write_wav(x, FS, tmp_path / "b.wav")
    assert p1.read_bytes() == p2.read_bytes()


def test_roundtrip_check_half_lsb(tmp_path):
    """roundtrip：PCM16 量化重建 vs 原始，容差半 LSB。"""
    x = np.random.RandomState(1).normal(0.0, 0.1, 8000)
    p = write_wav(x, FS, tmp_path / "c.wav")
    ok, diff = roundtrip_check(p, x)
    assert ok, f"最大偏差 {diff:.7f} > 半 LSB {0.5 * _LSB:.7f}"
    assert diff <= 0.5 * _LSB
