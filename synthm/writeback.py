"""写回：合成波形 → vibration_ad_raw 格式 .bin（验收中间产物）。

布局（FDL 声明）：20B 头（magic 4B + uint64 start_time_ms + uint32
sample_rate + uint16 channel_count + uint16 bit_width）+ int16 交织采样。
工程值换算 engineering = raw × 0.000305（FDL scale 声明）。
"""
from __future__ import annotations

import struct
import time
from pathlib import Path

import numpy as np

SCALE = 0.000305          # vibration_ad_raw FDL 声明（int16 raw → V）
HEADER_FMT = "<4sQIHH"    # magic + start_time_ms + sample_rate + ch + bit
VIB_FDL = "fdl_formats/vibration_ad_raw.yaml"  # 写回目标格式（模块常量）


def encode_waveform(waveform: np.ndarray, sample_rate_hz: int,
                    start_time_ms: int | None = None) -> bytes:
    """float V → int16 raw（round + clip）→ 20B 头 + 采样字节（单通道）。"""
    if start_time_ms is None:
        start_time_ms = time.time_ns() // 1_000_000
    raw = np.round(np.asarray(waveform, dtype=np.float64) / SCALE)
    raw = np.clip(raw, -32768, 32767).astype("<i2")
    header = struct.pack(HEADER_FMT, b"VIB1", int(start_time_ms),
                         int(sample_rate_hz), 1, 16)
    return header + raw.tobytes()


def write_bin(waveform: np.ndarray, sample_rate_hz: int, out_path: str | Path,
              start_time_ms: int | None = None) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(encode_waveform(waveform, sample_rate_hz, start_time_ms))
    return p


def roundtrip_check(bin_path: str | Path, fdl_path: str | Path,
                    waveform: np.ndarray) -> tuple[bool, float]:
    """FDL 解析回读：工程值 vs int16 量化重建值，容差半个 LSB。"""
    from app.fdl.field_reader import parse_file
    from app.fdl.validator import load_and_validate

    fdl = load_and_validate(str(fdl_path))
    parsed = parse_file(str(bin_path), fdl)
    # 单通道 record 语义：每条 record 的 channels 数组 1 元素，拼接回全波形
    ch = np.asarray([parsed.fields[f"samples.{i}.channels"][0]
                     for i in range(parsed.records)], dtype=np.float64)
    expected = np.round(np.asarray(waveform, dtype=np.float64) / SCALE)
    expected = np.clip(expected, -32768, 32767) * SCALE
    diff = float(np.max(np.abs(ch - expected)))
    return diff <= SCALE / 2.0, diff
