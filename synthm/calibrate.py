# -*- coding: utf-8 -*-
"""标定：从真实波形辨识共振频率与背景统计。

支持两类源
----------
1. CWRU parquet（`drive_end` 单通道，外部口径，12 kHz）
2. 平台 VIB 快照 json（多测点 × 多采样率，需指定 `position_id`）

两类源的共振带口径不同：CWRU 12 kHz 的共振带在 1 kHz 以上，而 MBR 主轴
2560 Hz 档的 Nyquist 只有 1280 Hz，band 下界必须随 Nyquist 收缩，否则
找不到有效频段。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


@dataclass
class CalibParams:
    resonance_hz: float            # 共振带中心频率（传递路径）
    background_sigma: float        # 低能量段（冲击间隙）噪声 std
    amp_range: tuple[float, float]  # 幅值范围（min, max）
    overall_rms: float             # 全波形 RMS（合成能量对齐目标）
    reference: np.ndarray          # 标定源波形（archive 分布对齐用）
    source_kind: str = "parquet"   # parquet | snapshot
    source_position_id: int | None = None
    source_fs_hz: float = 0.0


@dataclass
class SnapshotPick:
    """从快照里挑出的一条记录。"""

    position_id: int
    fs_hz: float
    x: np.ndarray
    ts: str = ""
    meta: dict = field(default_factory=dict)


def read_snapshot_picks(path: str | Path) -> list[SnapshotPick]:
    """读平台 VIB 快照，展开成逐记录列表（不清洗、不聚合）。

    顶层既可能是行式记录数组（整份 VIB 文件），也可能是单个记录对象
    （`*.json.head.json` 只落了首条）——两者在这里统一成列表。
    """
    with open(path, "r", encoding="utf-8-sig") as f:
        recs = json.load(f)
    if isinstance(recs, dict):
        recs = [recs]
    if not isinstance(recs, list) or not recs:
        raise ValueError(f"快照结构异常（期望非空数组）：{path}")
    out: list[SnapshotPick] = []
    for r in recs:
        out.append(SnapshotPick(
            position_id=int(r["positionId"]),
            fs_hz=float(r["samplingRate"]),
            x=np.asarray(r["floats"], dtype=np.float64),
            ts=str(r.get("ts", "")),
            meta={k: v for k, v in r.items() if k != "floats"},
        ))
    return out


def _pick(picks: list[SnapshotPick], fs: float, pid: int | None) -> SnapshotPick:
    """按采样率与测点号挑一条；fs 用 1e-6 相对容差（平台值是 244.140625 这类精确小数）。"""
    same_fs = [p for p in picks if abs(p.fs_hz - fs) / fs <= 1e-6]
    if not same_fs:
        avail = sorted({p.fs_hz for p in picks})
        raise ValueError(f"快照内无 fs={fs:g} 的记录，可用 {avail}")
    if pid is None:
        return same_fs[0]
    hit = [p for p in same_fs if p.position_id == pid]
    if not hit:
        avail = sorted({p.position_id for p in same_fs})
        raise ValueError(f"fs={fs:g} 下无 positionId={pid}，可用 {avail}")
    return hit[0]


def _resonance_band_lo(nyquist: float) -> float:
    """共振带下界：常规 1 kHz；Nyquist 不足时收缩到 0.7·Nyquist。"""
    return min(1000.0, 0.7 * nyquist)


def calibrate(source: str | Path, sample_rate_hz: float,
              position_id: int | None = None,
              resonance_hz: float | None = None) -> CalibParams:
    """辨识共振带中心、低能量段背景噪声、整体 RMS、幅值范围。

    `position_id` 仅对快照源有效：同一快照含 8 个测点 × 3 档采样率，
    必须指出「用哪个测点做能量与背景标定」。不给则取该采样率下第一条。
    `resonance_hz` 给定时跳过频域搜索（用于显式锁定共振带）。
    """
    p = Path(source)
    if p.suffix.lower() == ".json":
        pick = _pick(read_snapshot_picks(p), sample_rate_hz, position_id)
        x = pick.x
        kind, pid, fs_src = "snapshot", pick.position_id, pick.fs_hz
    else:
        table = pq.read_table(str(p))
        x = np.asarray(table.column("drive_end")[0].as_py(), dtype=np.float64)
        kind, pid, fs_src = "parquet", None, float(sample_rate_hz)

    nyq = 0.5 * float(sample_rate_hz)
    if resonance_hz is not None:
        fn = float(resonance_hz)
    else:
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        freqs = np.fft.rfftfreq(len(x), 1.0 / float(sample_rate_hz))
        band = freqs >= _resonance_band_lo(nyq)
        if not np.any(band):
            raise ValueError(
                f"共振带搜索区间为空：fs={sample_rate_hz:g} Nyquist={nyq:g}")
        fn = float(freqs[band][np.argmax(spec[band])])

    rms = float(np.sqrt(np.mean(x ** 2)))
    low = np.abs(x) < 0.5 * rms
    sigma = float(np.std(x[low])) if np.any(low) else float(np.std(x))
    return CalibParams(fn, sigma, (float(x.min()), float(x.max())), rms, x,
                       source_kind=kind, source_position_id=pid,
                       source_fs_hz=fs_src)
