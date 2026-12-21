"""gen_bt_sim.writeback — 产物 CSV 写回与 roundtrip（格式由标定探针声明）。

格式（与 fdl_formats/wind_gen_bt_csv.yaml 对齐）：UTF-8 BOM、`,` 分隔、单行表头
`fanId,timestamp,A1,BP,BS,BT,BU`、时间 `%Y/%m/%d %H:%M:%S`、数值 2 位小数。

roundtrip 容差 = 0.005 + 1e-9（2 位小数四舍五入的最大误差），逐值比对；
不通过即判写回层缺陷（失败即停）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from scada_sim.writeback import build_timestamps

__all__ = ["build_timestamps", "write_csv", "read_csv_matrix", "roundtrip_check"]

_RT_TOL = 0.005 + 1e-9


def encode_csv(X: np.ndarray, timestamps: np.ndarray, template, probe,
               fan_id: int) -> bytes:
    """X（n × 数据列）+ 时间戳 → 原生 CSV 字节流。"""
    cols = template.all_channel_indices()
    n = X.shape[0]
    stamps = np.datetime_as_string(np.asarray(timestamps), unit="s")
    stamps = [s.replace("-", "/").replace("T", " ") for s in stamps]
    a1 = X[:, cols["A1"]]
    bp = X[:, cols["BP"]]
    bs = X[:, cols["BS"]]
    bt = X[:, cols["BT"]]
    bu = X[:, cols["BU"]]
    fmt = f"{{:.{int(probe.decimals)}f}}"
    lines = [probe.header]
    for i in range(n):
        lines.append(",".join((
            str(int(fan_id)), stamps[i],
            fmt.format(a1[i]), fmt.format(bp[i]), fmt.format(bs[i]),
            fmt.format(bt[i]), fmt.format(bu[i]))))
    return (probe.line_ending.join(lines) + probe.line_ending).encode(probe.encoding)


def write_csv(X: np.ndarray, timestamps: np.ndarray, template, probe,
              fan_id: int, out_path: str | Path) -> Path:
    """写回 CSV（目录自动创建）。"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(encode_csv(X, timestamps, template, probe, fan_id))
    return p


def read_csv_matrix(csv_path: str | Path, probe) -> np.ndarray:
    """读回数据列（A1/BP/BS/BT/BU 列序，跳过表头）。"""
    text = Path(csv_path).read_text(encoding=probe.encoding)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return np.zeros((0, 5), dtype=np.float64)
    rows = []
    for ln in lines[1:]:
        cells = ln.split(",")
        rows.append([float(v) for v in cells[2:7]])
    return np.asarray(rows, dtype=np.float64)


def roundtrip_check(csv_path: str | Path, X: np.ndarray,
                    probe) -> tuple[bool, float]:
    """写回 → 读回 → 逐值比对；返回 (是否在 2 位小数容差内, 最大绝对差)。"""
    got = read_csv_matrix(csv_path, probe)
    want = np.asarray(X, dtype=np.float64)
    if got.shape != want.shape:
        return False, float("inf")
    if want.size == 0:
        return True, 0.0
    diff = float(np.max(np.abs(got - want)))
    return diff <= _RT_TOL, diff
