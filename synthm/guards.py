"""synthm.guards — VIB 七类守卫的取值解析层（结构对齐 gen_bt_sim.guards）。

取值优先级：**task 显式 > 标定源/严重度表推导 > 保守默认**。任何一项缺失都
不中止生成，只把来源记进 `audit/<task_id>.guards.json`，让下游知道哪些
值是拍脑袋定的。

七类守卫：
1. 严重度标尺     target             task.mode / guards 显式 > 模态严重度表派生
2. 调制结构       modulation_index / sideband_order / whirl_order
3. 物理约束       resonance_hz / peak_limit_v
4. 噪声下限       background_sigma / rms_floor / sigma_cv_max
5. 故障增益       snr_db
6. 检出阈值       tolerance / sideband_min
7. 结构闸         fs_hz / n_points / channel_count

可推导项来自标定源统计（profile）或标定结果（calibrate.CalibParams）；
样本给不出边界的原因（如峰值的物理满量程护栏）回落默认并如实标注。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .models.machinery import severity_params as mode_severity

# 与标定 / 合成 / 闸门现役常量同源；改这里等于改默认行为
DEFAULT_TOLERANCE = 0.35       # G2M 模态签名容差（与 EC dominance 同口径 ±35%）
DEFAULT_SIDEBAND_MIN = 0.02    # 调制模态边带比下限
DEFAULT_PEAK_LIMIT_V = 9.0     # int16 满量程 32767×0.000305≈9.994 的 90% 护栏
DEFAULT_SNR_DB = 20.0
DEFAULT_RESONANCE_HZ = 1000.0
DEFAULT_BACKGROUND_SIGMA = 0.01
RMS_FLOOR = 0.01               # noisecheck VIB_LOW_RMS 归一化底线
SIGMA_CV_MAX = 0.5             # 跨记录背景 sigma 变异系数上限
SIGMA_BOUND = (1e-6, 1.0)      # 标定源背景 sigma 物理夹逼
WHIRL_DEFAULT = 0.45


@dataclass
class Guard:
    """单个守卫值 + 来源痕迹。"""

    value: Any
    source: str          # task | derived | default（可带 +clamp 后缀）
    rule: str

    def to_row(self) -> dict:
        return {"value": self.value, "source": self.source, "rule": self.rule}


@dataclass
class Guards:
    """已解析的守卫集合（全部字段都有值，缺省即默认）。"""

    mode: str | None
    channel_fault: str | None
    target: float
    modulation_index: float
    sideband_order: float
    whirl_order: float
    resonance_hz: float
    peak_limit_v: float
    background_sigma: float
    rms_floor: float
    sigma_cv_max: float
    snr_db: float
    tolerance: float
    sideband_min: float
    fs_hz: float
    n_points: int
    channel_count: int
    strict: bool
    report: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return self.report


def _attr(spec, name):
    return getattr(spec, name, None) if spec is not None else None


def _record_stats(x: np.ndarray) -> dict:
    """单条记录统计：与 calibrate 同一口径（低能量段 std 作背景 sigma）。"""
    v = np.asarray(x, dtype=np.float64)
    n = int(v.size)
    if n == 0:
        return {"n_points": 0, "rms": 0.0, "sigma": 0.0, "kurt": 0.0,
                "crest": 0.0, "peak": 0.0}
    rms = float(np.sqrt(np.mean(v ** 2)))
    low = np.abs(v) < 0.5 * rms
    sigma = (float(np.std(v[low])) if np.any(low)
             else float(np.std(v)))
    ac = v - float(v.mean())
    sig = float(ac.std())
    if sig > 0.0:
        kurt = float(np.mean((ac / sig) ** 4))
        crest = float(np.max(np.abs(ac)) / sig)
    else:
        kurt = 0.0
        crest = 0.0
    return {"n_points": n, "rms": rms, "sigma": sigma, "kurt": kurt,
            "crest": crest, "peak": float(np.max(np.abs(v)))}


def profile(source, fs: float, position_id: int | None = None) -> dict:
    """标定前从标定源取推导所需统计（支持平台快照 json 与 CWRU parquet）。

    快照源按 fs（1e-6 相对容差）与 position_id 筛选记录，跨记录给
    sigma_cv（背景噪声平稳性）；缺源/缺列时返空 dict，各守卫回落默认。
    """
    p = Path(source)
    if not p.exists():
        return {}
    if p.suffix.lower() == ".json":
        from .calibrate import read_snapshot_picks
        try:
            picks = read_snapshot_picks(p)
        except Exception:
            return {}
        same_fs = [pk for pk in picks
                   if abs(pk.fs_hz - float(fs)) / float(fs) <= 1e-6]
        if not same_fs:
            return {}
        n_channels = len({pk.position_id for pk in same_fs})
        sel = ([pk for pk in same_fs if pk.position_id == position_id]
               if position_id is not None else same_fs)
        if not sel:
            sel = same_fs
        xs = [pk.x for pk in sel]
        kind = "snapshot"
    else:
        import pyarrow.parquet as pq
        try:
            table = pq.read_table(str(p))
            x = np.asarray(table.column("drive_end")[0].as_py(),
                           dtype=np.float64)
        except Exception:
            return {}
        xs = [x]
        n_channels = 1
        kind = "parquet"

    stats = [_record_stats(x) for x in xs]
    sigmas = [s["sigma"] for s in stats if s["sigma"] > 0.0]
    sig_mean = float(np.mean(sigmas)) if sigmas else 0.0
    sig_cv = (float(np.std(sigmas)) / sig_mean
              if len(sigmas) > 1 and sig_mean > 0.0 else 0.0)
    return {
        "source_kind": kind,
        "fs_hz": float(fs),
        "n_records": len(stats),
        "n_points": int(np.median([s["n_points"] for s in stats])),
        "rms": round(float(np.mean([s["rms"] for s in stats])), 6),
        "sigma": round(sig_mean, 6),
        "sigma_cv": round(sig_cv, 4),
        "kurt": round(float(np.mean([s["kurt"] for s in stats])), 3),
        "crest": round(float(np.mean([s["crest"] for s in stats])), 3),
        "peak": round(float(np.max([s["peak"] for s in stats])), 6),
        "n_channels": int(n_channels),
    }


def resolve(task, cal=None, prof: dict | None = None) -> Guards:
    """解析七类守卫。prof = profile(source, fs, position_id) 的产物。"""
    ms = getattr(task, "mode", None)
    gs = getattr(task, "guards", None)
    prof = prof or {}
    mode = ms.mode if ms is not None else None
    channel_fault = None
    if mode == "VS":
        channel_fault = (ms.channel_fault or "dc_offset")
    band = getattr(getattr(task, "fault", None), "severity_band", None) \
        or "healthy"
    sev = mode_severity(band, mode, channel_fault) if mode else {}

    # 1) 严重度标尺：VS 用异常度量，其余用主谱线主导度
    if mode == "VS":
        if ms.anomaly_target is not None:
            target = Guard(float(ms.anomaly_target), "task",
                           "task.mode.anomaly_target")
        elif _attr(gs, "target") is not None:
            target = Guard(float(gs.target), "task", "task.guards.target")
        elif sev:
            target = Guard(float(sev.get("anomaly", 0.0)), "derived",
                           f"严重度档 {band} → VS({channel_fault}) 异常度量表")
        else:
            target = Guard(0.0, "default", "无模态严重度表")
    else:
        if ms is not None and ms.target_dominance is not None:
            target = Guard(float(ms.target_dominance), "task",
                           "task.mode.target_dominance")
        elif _attr(gs, "target") is not None:
            target = Guard(float(gs.target), "task", "task.guards.target")
        elif sev:
            target = Guard(
                float(sev.get("dominance", 0.0)), "derived",
                f"严重度档 {band} → 模态 {mode} 主谱线主导度表")
        else:
            target = Guard(0.0, "default", "非模态任务，无主导度标尺")

    # 2) 调制结构
    if ms is not None and ms.modulation_index is not None:
        mod = Guard(float(ms.modulation_index), "task",
                    "task.mode.modulation_index")
    elif _attr(gs, "modulation_index") is not None:
        mod = Guard(float(gs.modulation_index), "task",
                    "task.guards.modulation_index")
    elif getattr(getattr(task, "fault", None), "modulation_index", None) \
            is not None:
        mod = Guard(float(task.fault.modulation_index), "task",
                    "task.fault.modulation_index")
    elif mode in ("GD", "FP") and sev:
        mod = Guard(float(sev.get("modulation_index", 0.0)), "derived",
                    f"严重度档 {band} → 模态 {mode} 调制深度表")
    else:
        mod = Guard(0.0, "default", "非调制模态（无 GD/FP 边带）")

    if ms is not None and "sideband_order" in ms.model_fields_set:
        sb_order = Guard(float(ms.sideband_order), "task",
                         "task.mode.sideband_order")
    else:
        sb_order = Guard(1.0, "default", "默认转频边带（±1×fr）")

    if ms is not None and "whirl_order" in ms.model_fields_set:
        whirl = Guard(float(ms.whirl_order), "task", "task.mode.whirl_order")
    else:
        whirl = Guard(WHIRL_DEFAULT, "default", "默认油膜涡动 0.45×fr")

    # 3) 物理约束
    cal_res = getattr(cal, "resonance_hz", None) if cal is not None else None
    cal_reson = getattr(getattr(task, "calibration", None), "resonance_hz", None)
    if cal_reson is not None:
        res = Guard(float(cal_reson), "task", "task.calibration.resonance_hz")
    elif cal_res is not None:
        res = Guard(float(cal_res), "derived", "标定辨识共振带（calibrate）")
    else:
        res = Guard(DEFAULT_RESONANCE_HZ, "default",
                    "默认共振带 1000 Hz（低频标本由标定覆盖）")

    if _attr(gs, "peak_limit_v") is not None:
        peak = Guard(float(gs.peak_limit_v), "task", "task.guards.peak_limit_v")
    else:
        peak = Guard(DEFAULT_PEAK_LIMIT_V, "default",
                     "int16 满量程 9.994V 的 90% 护栏")

    # 4) 噪声下限
    cal_sig = getattr(cal, "background_sigma", None) if cal is not None else None
    prof_sig = prof.get("sigma") if prof else None
    lo, hi = SIGMA_BOUND
    if cal_sig is not None and float(cal_sig) > 0.0:
        q = float(cal_sig)
        v = round(min(max(q, lo), hi), 6)
        bg = Guard(v, "derived+clamp" if abs(v - q) > 1e-6 else "derived",
                   f"标定背景 sigma {q:.6g}"
                   + (f"，夹逼到 [{lo:g}, {hi:g}]" if abs(v - q) > 1e-6 else ""))
    elif prof_sig is not None and float(prof_sig) > 0.0:
        q = float(prof_sig)
        v = round(min(max(q, lo), hi), 6)
        bg = Guard(v, "derived+clamp" if abs(v - q) > 1e-6 else "derived",
                   f"标定源低能量段 std {q:.6g}"
                   + (f"，夹逼到 [{lo:g}, {hi:g}]" if abs(v - q) > 1e-6 else ""))
    else:
        bg = Guard(DEFAULT_BACKGROUND_SIGMA, "default", "默认背景 sigma 0.01")

    rms_floor = Guard(RMS_FLOOR, "default",
                      "noisecheck VIB_LOW_RMS 底线（归一化 0.01）")
    sigma_cv_max = Guard(SIGMA_CV_MAX, "default",
                         "跨记录背景 sigma 变异系数上限 0.5")

    # 5) 故障增益 / 信噪比
    if _attr(gs, "snr_db") is not None:
        snr = Guard(float(gs.snr_db), "task", "task.guards.snr_db")
    elif getattr(getattr(task, "synthesis", None), "snr_db", None) is not None:
        snr = Guard(float(task.synthesis.snr_db), "task",
                    "task.synthesis.snr_db")
    else:
        snr = Guard(DEFAULT_SNR_DB, "default", "默认信噪比 20 dB")

    # 6) 检出阈值
    if _attr(gs, "tolerance") is not None:
        tol = Guard(float(gs.tolerance), "task", "task.guards.tolerance")
    else:
        tol = Guard(DEFAULT_TOLERANCE, "default",
                    "模态签名容差 ±35%（与 EC dominance 同口径）")
    if _attr(gs, "sideband_min") is not None:
        sbmin = Guard(float(gs.sideband_min), "task",
                      "task.guards.sideband_min")
    else:
        sbmin = Guard(DEFAULT_SIDEBAND_MIN, "default",
                      "调制模态边带比下限 0.02")

    # 7) 结构闸
    fs_hz = Guard(float(task.operating.sample_rate_hz), "task",
                  "task.operating.sample_rate_hz")
    n_points = Guard(
        int(round(float(task.operating.sample_rate_hz)
                  * float(task.operating.duration_s))), "task",
        "task.operating.sample_rate_hz × duration_s")
    if prof.get("n_channels"):
        ch = Guard(int(prof["n_channels"]), "derived",
                   f"标定源 fs={float(task.operating.sample_rate_hz):g} 下通道数")
    else:
        ch = Guard(1, "default", "单通道任务")

    strict = bool(_attr(gs, "strict") or False)

    rows = [target, mod, sb_order, whirl, res, peak, bg, rms_floor,
            sigma_cv_max, snr, tol, sbmin, fs_hz, n_points, ch]
    srcs = [r.source.split("+")[0] for r in rows]
    report = {
        "mode": mode,
        "channel_fault": channel_fault,
        "1_severity": {"target": target.to_row()},
        "2_modulation": {
            "modulation_index": mod.to_row(),
            "sideband_order": sb_order.to_row(),
            "whirl_order": whirl.to_row(),
        },
        "3_physical": {"resonance_hz": res.to_row(),
                       "peak_limit_v": peak.to_row()},
        "4_noise": {"background_sigma": bg.to_row(),
                    "rms_floor": rms_floor.to_row(),
                    "sigma_cv_max": sigma_cv_max.to_row()},
        "5_fault_gain": {"snr_db": snr.to_row()},
        "6_detect": {"tolerance": tol.to_row(),
                     "sideband_min": sbmin.to_row()},
        "7_structure": {"fs_hz": fs_hz.to_row(),
                        "n_points": n_points.to_row(),
                        "channel_count": ch.to_row()},
        "strict": strict,
        "summary": {
            "task": srcs.count("task"),
            "derived": srcs.count("derived"),
            "default": srcs.count("default"),
            "total": len(srcs),
        },
    }
    if prof:
        report["0_profile"] = prof
    return Guards(
        mode=mode, channel_fault=channel_fault,
        target=float(target.value), modulation_index=float(mod.value),
        sideband_order=float(sb_order.value), whirl_order=float(whirl.value),
        resonance_hz=float(res.value), peak_limit_v=float(peak.value),
        background_sigma=float(bg.value), rms_floor=float(rms_floor.value),
        sigma_cv_max=float(sigma_cv_max.value), snr_db=float(snr.value),
        tolerance=float(tol.value), sideband_min=float(sbmin.value),
        fs_hz=float(fs_hz.value), n_points=int(n_points.value),
        channel_count=int(ch.value), strict=strict, report=report,
    )


def dump(path, g: Guards) -> None:
    """把守卫快照写到 audit/<task_id>.guards.json。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(g.as_dict(), ensure_ascii=False, indent=2,
                            default=str), encoding="utf-8")
