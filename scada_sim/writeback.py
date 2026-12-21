"""scada_sim.writeback — DCS 原生 CSV 写回（格式复刻 + roundtrip 校验）。

格式复刻依据 = CsvProbe（calibrate 从真实 GBK CSV 原始字节探得）：
- GBK 编码 / CRLF 行尾 / 6 位小数 / `$SegmentID` 恒 0；
- 时间戳 "m/d/yyyy H:M:S"，各字段补零特征按探针 dt_fmt（实测全字段无补零）。
写回确定性：无额外时间字段、无随机性 → 同输入两次写回字节一致（判据 6）。
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np


def build_timestamps(start_time: str, n: int, interval_s: int) -> np.ndarray:
    """起时刻 + n × 采样间隔 → datetime64[s] 数组。

    起时刻按 "YYYY-MM-DD HH:MM:SS" 解析（容忍 m/d 无前导零与 ISO 'T' 分隔）。
    """
    t0 = _parse_start_time(start_time)
    base = np.datetime64(t0.strftime("%Y-%m-%dT%H:%M:%S"))
    secs = np.arange(int(n), dtype=np.int64) * int(interval_s)
    return (base + secs.astype("timedelta64[s]")).astype("datetime64[s]")


def _parse_start_time(s: str) -> datetime:
    try:
        return datetime.strptime(str(s).strip().replace("T", " "),
                                 "%Y-%m-%d %H:%M:%S")
    except ValueError:
        raise ValueError(
            f"无法解析起始时间 {s!r}（期望 YYYY-MM-DD HH:MM:SS）") from None


def encode_csv(X, timestamps, template, probe, scale_mode: str = "phase_b") -> bytes:
    """数值矩阵 → GBK 字节流（表头逐字复刻探针；行 = 时间 + SegmentID + 6 数据列）。"""
    X = np.asarray(X, dtype=np.float64)
    timestamps = np.asarray(timestamps)
    n = int(X.shape[0])
    if timestamps.size != n:
        raise ValueError(f"时间戳数 {timestamps.size} != 数据行数 {n}")
    cols = template.data_columns()
    if X.shape[1] != len(cols):
        raise ValueError(f"数据列数 {X.shape[1]} != 模板列数 {len(cols)}")

    header = str(probe.header_line or "")
    if not header:                                 # 探针缺失：按模板列名回退
        header = "$Timestamp,$SegmentID," + ",".join(cols)
    fmt = dict(probe.dt_fmt or {})
    dec = max(int(probe.decimals), 0)
    seg = int(probe.segment_id_value)
    eol = str(probe.line_ending or "\r\n")

    lines = [header]
    for i in range(n):
        vals = ",".join(f"{float(v):.{dec}f}" for v in X[i])
        lines.append(f"{_fmt_ts(timestamps[i], fmt)},{seg},{vals}")
    return (eol.join(lines) + eol).encode(str(probe.encoding or "gbk"))


def write_csv(X, timestamps, template, probe, out_path) -> Path:
    """写回 DCS 原生 CSV（目录自动创建）。"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(encode_csv(X, timestamps, template, probe))
    return p


def roundtrip_check(csv_path, X, probe) -> tuple[bool, float]:
    """写回 → 读回 → 逐点比对；返回 (是否在 0.5e-6 容差内, 最大绝对差)。"""
    X = np.asarray(X, dtype=np.float64)
    got = read_csv_matrix(csv_path, probe)
    if got.shape != X.shape:
        return False, float("inf")
    if X.size == 0:
        return True, 0.0
    diff = float(np.max(np.abs(got - X)))
    return bool(diff <= 0.5e-6), diff


def read_csv_matrix(csv_path, probe) -> np.ndarray:
    """GBK CSV → 数值矩阵（跳表头/时间戳/`$SegmentID`，取尾部数据列）。"""
    p = Path(csv_path)
    text = p.read_bytes().decode(str(probe.encoding or "gbk"), errors="strict")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return np.zeros((0, 0), dtype=np.float64)
    rows = []
    for ln in lines[1:]:
        parts = ln.split(",")
        rows.append([float(v) for v in parts[2:]])
    return np.asarray(rows, dtype=np.float64)


# ---------------------------------------------------------------- 内部

def _fmt_ts(ts: np.datetime64, fmt: dict) -> str:
    """datetime64 → "m/d/yyyy H:M:S"（各字段补零特征按探针 dt_fmt）。"""
    s = np.datetime_as_string(np.datetime64(ts, "s"), unit="s")   # "2024-01-01T00:00:00"
    year, month, day = s[0:4], s[5:7], s[8:10]
    hour, minute, second = s[11:13], s[14:16], s[17:19]
    month = month if fmt.get("month_lz") else str(int(month))
    day = day if fmt.get("day_lz") else str(int(day))
    hour = hour if fmt.get("hour_lz") else str(int(hour))
    minute = minute if fmt.get("minute_lz") else str(int(minute))
    second = second if fmt.get("second_lz") else str(int(second))
    return f"{month}/{day}/{year} {hour}:{minute}:{second}"
