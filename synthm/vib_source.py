# -*- coding: utf-8 -*-
"""真实 VIB 快照读取与 L2 标定反演（只读，不写回原始目录）。

平台导出格式
-----------
顶层是一个数组、10 条记录，每条 = 一个测点（`positionId`）的完整波形
（`floats`，恒 32768 点），带自己的 `samplingRate`。四条记录共用同一个
`ts`，说明这是「同一时刻 10 个测点的多尺度快照」而不是一条连续时间序列。

文件带 UTF-8 BOM，`json.load(open(p, encoding="utf-8"))` 会直接抛
Unexpected UTF-8 BOM，必须用 `utf-8-sig`。

已确认的不可用字段（见基线文档 §2）
- `vibRms1` 恒为 0.01，是占位填充
- `meanWindSpeed` / `meanGenSpeed` 在 734 kW 工况下为 0，同为占位
→ 所有物理量必须从 `floats` 自行重算。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .acquisition import Quantizer, infer_quantizer


# ---------------------------------------------------------------- 原始快照
def load_snapshot(path: str | Path) -> list[dict]:
    """读平台导出的 VIB 快照 json（utf-8-sig）。"""
    with open(path, "r", encoding="utf-8-sig") as f:
        recs = json.load(f)
    if not isinstance(recs, list) or not recs:
        raise ValueError(f"快照结构异常（期望非空数组）：{path}")
    return recs


def read_channels(recs: list[dict]) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """记录列表 → {positionId: 波形}、{positionId: fs}。"""
    waves: dict[int, np.ndarray] = {}
    fs_map: dict[int, float] = {}
    for r in recs:
        pid = int(r["positionId"])
        waves[pid] = np.asarray(r["floats"], dtype=np.float64)
        fs_map[pid] = float(r["samplingRate"])
    return waves, fs_map


# ---------------------------------------------------------------- 通道统计
@dataclass
class ChannelStat:
    """一个测点的可复算统计量（与 features.json 的 time/quant 段同义）。"""

    position_id: int
    fs_hz: float
    n: int
    rms: float
    std: float
    p2p: float
    kurtosis: float
    skew: float
    crest: float
    neg_pos: float
    uniq: int
    min_step: float
    implied_levels: int
    quant: Quantizer

    def to_dict(self) -> dict:
        return {
            "positionId": self.position_id,
            "fs_hz": self.fs_hz,
            "n": self.n,
            "rms": self.rms,
            "std": self.std,
            "p2p": self.p2p,
            "kurtosis": self.kurtosis,
            "skew": self.skew,
            "crest": self.crest,
            "neg_pos": self.neg_pos,
            "uniq": self.uniq,
            "min_step": self.min_step,
            "implied_levels": self.implied_levels,
            "quant": self.quant.describe(),
        }


def channel_stat(pid: int, x: np.ndarray, fs: float) -> ChannelStat:
    """按基线文档 §三 的口径算 8 个时域量 + 量化特征。

    口径注意：峭度为 Pearson 定义（正态 = 3），偏度不校正；负正幅值比用
    |min|/max，对单向冲击敏感（齿轮箱点蚀的关键判别量）。
    """
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    rms = float(np.sqrt(np.mean(a ** 2)))
    std = float(np.std(a))
    mu = float(np.mean(a))
    if std > 0:
        z = (a - mu) / std
        kurt = float(np.mean(z ** 4))
        skew = float(np.mean(z ** 3))
    else:
        kurt = skew = 0.0
    pos = float(a.max()) if a.size else 0.0
    neg = float(a.min()) if a.size else 0.0
    d = np.abs(np.diff(a))
    d = d[d > 0.0]
    min_step = float(d.min()) if d.size else 0.0
    uniq = int(np.unique(a).size)
    p2p = float(pos - neg)
    implied = int(round(p2p / min_step)) if min_step > 0 else uniq
    return ChannelStat(
        position_id=pid, fs_hz=float(fs), n=int(a.size),
        rms=rms, std=std, p2p=p2p, kurtosis=kurt, skew=skew,
        crest=float(pos / rms) if rms > 0 else 0.0,
        neg_pos=float(abs(neg) / pos) if pos > 0 else 0.0,
        uniq=uniq, min_step=min_step, implied_levels=implied,
        quant=infer_quantizer(a),
    )


# ---------------------------------------------------------------- 案例标定
@dataclass
class SnapshotCalib:
    """一个真实案例的 L2 标定结果。

    `waveforms` 保留原始波形，供 P2 的干扰层反演使用；
    `to_dict()` 不写波形，落盘只保存标量与量化器。
    """

    case: str
    source_path: str
    ts: str
    fs_map: dict[int, float]
    stats: dict[int, ChannelStat]
    waveforms: dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def quantizers(self) -> dict[int, Quantizer]:
        return {pid: s.quant for pid, s in self.stats.items()}

    @property
    def positions(self) -> list[int]:
        return sorted(self.stats)

    def to_dict(self) -> dict:
        return {
            "case": self.case,
            "source_path": self.source_path,
            "ts": self.ts,
            "fs_map": {str(k): v for k, v in self.fs_map.items()},
            "channels": {str(k): v.to_dict() for k, v in self.stats.items()},
        }


def calibrate_snapshot(path: str | Path, *, case: str | None = None) -> SnapshotCalib:
    """读一个快照文件并产出全部通道标定。"""
    p = Path(path)
    recs = load_snapshot(p)
    waves, fs_map = read_channels(recs)
    stats = {pid: channel_stat(pid, waves[pid], fs_map[pid]) for pid in waves}
    ts = str(recs[0].get("ts", ""))
    return SnapshotCalib(
        case=case or p.stem, source_path=str(p), ts=ts,
        fs_map=fs_map, stats=stats, waveforms=waves,
    )


def calibrate_case_dir(case_dir: str | Path) -> list[SnapshotCalib]:
    """一个案例目录下可能有多个时间点的快照（如 0003 / 0005），逐个标定。"""
    d = Path(case_dir)
    files = sorted(d.glob("*-VIB-*.json"))
    if not files:
        raise FileNotFoundError(f"{d} 下没有 *-VIB-*.json")
    return [calibrate_snapshot(f) for f in files]


def save_calib_json(calibs: list[SnapshotCalib], out_path: str | Path) -> Path:
    """落盘为 L2 标定文件（不含波形）。"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"n_snapshots": len(calibs), "snapshots": [c.to_dict() for c in calibs]}
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


# ---------------------------------------------------------------- 基线加载
@dataclass
class ChannelBaseline:
    """G3/G4 闸门逐通道比对的容差基准（来自 features.json）。"""

    position_id: int
    fs_hz: float
    rms: float
    p2p: float
    kurtosis: float
    skew: float
    crest: float
    neg_pos: float
    implied_levels: int
    min_step: float
    octave_energy: dict[str, float] = field(default_factory=dict)


def load_baseline(features_json: str | Path, stem: str | None = None,
                  ) -> dict[int, ChannelBaseline]:
    """从 hn_vib_features.py 的 features.json 加载逐通道基线。

    结构：`files[<stem>].channels[<pid 字符串>].{time, quant, octave_energy}`。
    不给 stem 时取第一个文件。
    """
    with open(features_json, "r", encoding="utf-8-sig") as f:
        doc = json.load(f)
    files = doc.get("files", {})
    if not files:
        raise ValueError(f"features.json 无 files 段：{features_json}")
    key = stem or next(iter(files))
    if key not in files:
        raise KeyError(f"features.json 无该 stem：{key}（现有 {list(files)}）")

    out: dict[int, ChannelBaseline] = {}
    for pid_s, ch in files[key]["channels"].items():
        t = ch.get("time", {})
        q = ch.get("quant", {})
        oct_e = {e["band"]: float(e["ratio"])
                 for e in ch.get("octave_energy", []) if "band" in e}
        out[int(pid_s)] = ChannelBaseline(
            position_id=int(pid_s),
            fs_hz=float(ch.get("fs_hz", 0.0)),
            rms=float(t.get("rms", 0.0)),
            p2p=float(t.get("p2p", 0.0)),
            kurtosis=float(t.get("kurtosis", 0.0)),
            skew=float(t.get("skewness", 0.0)),
            crest=float(t.get("peak_factor", 0.0)),
            neg_pos=float(t.get("neg_pos_ratio", 1.0)),
            implied_levels=int(q.get("implied_levels", 0) or 0),
            min_step=float(q.get("min_step", 0.0) or 0.0),
            octave_energy=oct_e,
        )
    return out
