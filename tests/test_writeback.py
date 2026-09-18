"""写回：vibration_ad_raw .bin 字节布局 + FDL 解析回读 roundtrip。"""
from pathlib import Path

import numpy as np

from synthm.writeback import SCALE, encode_waveform, roundtrip_check, write_bin

VIB_FDL = (Path(__file__).resolve().parents[1] /
           "fdl_formats" / "vibration_ad_raw.yaml")


def test_header_layout():
    blob = encode_waveform(np.zeros(100), 12000, start_time_ms=1700000000000)
    assert len(blob) == 20 + 100 * 2  # 20B 头 + int16 采样
    assert blob[:4] == b"VIB1"
    assert int.from_bytes(blob[12:16], "little") == 12000  # sample_rate
    assert int.from_bytes(blob[16:18], "little") == 1       # channel_count
    assert int.from_bytes(blob[18:20], "little") == 16      # bit_width


def test_int16_quantization():
    wave = np.array([0.0, SCALE, -SCALE, 10.0, -10.0])
    blob = encode_waveform(wave, 12000, start_time_ms=1700000000000)
    raw = np.frombuffer(blob[20:], dtype="<i2")
    # 负向饱和到 int16 最小值 -32768（非对称范围 [-32768, 32767]）
    assert list(raw) == [0, 1, -1, 32767, -32768]


def test_roundtrip_fdl_readback(tmp_path):
    fs, n = 12000, 1000
    t = np.arange(n) / fs
    wave = 0.1 * np.sin(2 * np.pi * 50.0 * t)
    bin_path = write_bin(wave, fs, tmp_path / "t.bin",
                         start_time_ms=1700000000000)
    ok, diff = roundtrip_check(bin_path, VIB_FDL, wave)
    assert ok, f"回读最大偏差 {diff:.6f}V 超半个 LSB"
