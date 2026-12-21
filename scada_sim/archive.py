"""scada_sim.archive — 归档：DCS CSV → Parquet（复用 FDL converter）+ EVT 挂接 + run.json。

相对 blade 系列的扩展（计划 B5 步骤 2 / 设计 §7.1-7.3）：
- run.json 增 `expected_findings` 数组 + `input_samples.conditions`（scale_mode /
  duration_days / sample_interval_s / start_time）+ params 四段 + evals 留痕；
- audit 增 `<task_id>.calib.json`（CalibParams 序列化快照，标定溯源）；
- dist_alignment 按 SCADA 口径重定义（联合模式 TV + 运行段/导叶/低值段相对误差），
  低值段对齐按 p50 口径（设计 §10 判据 3），非 p50 键为证据字段。

产物矩阵（§7.1）：EVT 三件（<format>.parquet / <format>.schema.json /
descriptors/<EVT_ID>.json）+ audit（run.json / calib.json / validation×2 / evals×4）。

维度③ 训练可用性原料（m14-eval §2.4/§4.3，生成侧负责交齐原料）：
- 类别标注：descriptor.label 与 audit/<id>.labels.json（生成条件标签，按 fault 配置派生/反推并留痕 source/method）；
- 任务级类别/工况台账：<out_root>/categories_manifest.json（跨任务聚合）；
- 值域分位包络对照：run.json.value_envelope 与 audit/<id>.envelope.json（真实 vs 合成分位）；
- 样本级特征导出：audit/<id>.sample_features.json（含 feature_spec 特征表示层约定）；
- 切片清单：audit/<id>.slices.json（按天切片 + 状态段摘要）。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import ALGORITHM_VERSION, CALIBER_VER, QUALITY_SCHEMA_VER
from .calibrate import (CalibParams, _diff_std_lowpass, _segments, _states_of,
                        calib_to_json)
from .features import (envelope, hist_density, in_envelope, kl_density,
                       kl_divergence, mmd_rbf, mode_distribution,
                       run_len_quantiles, tv_distance)
from .state_machine import OFF, RUN, STANDBY, segments
from .task import TaskConfig

_ROOT = Path(__file__).resolve().parents[1]

# 阈值映射 0–1 分（与 evals 统计卡同口径，随 caliber_ver 冻结）
_METRIC_THRESHOLDS = {
    "mode_tv": 0.15,
    "run_mean_relerr_max": 0.02,
    "diff_std_relerr_max": 0.30,
    "vane_p50_relerr_max": 0.05,
    "low_p50_relerr_max": 0.20,
}


def out_root_of(task: TaskConfig) -> Path:
    """任务输出根目录（相对路径按 synthmdata 仓库根解析）。"""
    out_root = Path(task.output.root)
    return out_root if out_root.is_absolute() else _ROOT / out_root


def task_dir_of(task: TaskConfig) -> Path:
    """任务归档目录 <out_root>/<task_id>。"""
    return out_root_of(task) / task.task_id


def evt_id_of(task: TaskConfig) -> str:
    """task_id SYN-SCADA-20260917-001 → EVT_SYN_20260917_001。"""
    parts = task.task_id.split("-")  # [SYN, SCADA, 20260917, 001]
    return f"EVT_{parts[0]}_{parts[2]}_{parts[3]}"


def _ref(p: str | Path, out_root: Path) -> str:
    """证据引用：out_root 内 → 相对路径（/ 分隔）；外 → 绝对路径。"""
    p = Path(p)
    try:
        return str(p.relative_to(out_root)).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


def _relerr(s: float, r: float, floor: float) -> float:
    """|s−r| / max(|r|, floor)（地板防除零：低值/导叶段 13# 贴零）。"""
    return float(abs(float(s) - float(r)) / max(abs(float(r)), float(floor)))


def _unit_stats(calib: CalibParams, cf: np.ndarray,
                cg: np.ndarray) -> tuple[float, float, float, float]:
    """单台合成口径统计 (run 均值, HF 残差 diff std, 运行域导叶 p50, 低值段 p50)。

    与 reference_stats 同口径；dist_alignment 与 evals 统计卡共用本函数——
    口径只此一份，防止复刻漂移。
    """
    run = cf > calib.run_threshold
    mu_s = float(cf[run].mean()) if run.any() else 0.0
    ds_s = _diff_std_lowpass(cf, _segments(_states_of(cf))) if run.any() else 0.0
    vp_s = float(np.median(cg[run])) if run.any() else 0.0
    low = cf[cf <= calib.run_threshold]
    lp_s = float(np.median(low)) if low.size else 0.0
    return mu_s, ds_s, vp_s, lp_s


def dist_alignment(calib: CalibParams, X_synth: np.ndarray) -> dict:
    """SCADA 对齐层指标（判据 2/3 证据）。

    X 列序约定 = (unit0.current, unit0.guide_vane, unit1.current, …)，
    unit 序 = calib.units（标定单位序，按 CF001 列名正则排序，与模板 11/12/13 一致）。

    返回 {mode_tv, run_mean_relerr{台}, diff_std_relerr{台}, vane_p50_relerr{台},
          low_p50_relerr{台}, run_len_p50{台}} + 各 *_max 汇总。
    与 reference_stats 同口径：运行段 = CF > run_threshold；diff_std 复刻
    calibrate._diff_std_lowpass（长运行段去 61min 滚动均值 HF 残差）；vane 取运行域
    p50；低值段 = CF ≤ run_threshold 的 p50（分母地板 1.0）。
    """
    ref = calib.reference_stats or {}
    units = list(calib.units)
    states = {u: _states_of(X_synth[:, 2 * i])
              for i, u in enumerate(units)}
    mode_tv = tv_distance(mode_distribution(states),
                          ref.get("patterns", {}))

    run_mean: dict[str, float] = {}
    diff_std: dict[str, float] = {}
    vane_p50: dict[str, float] = {}
    low_p50: dict[str, float] = {}
    run_len: dict[str, float | None] = {}
    for i, u in enumerate(units):
        mu_s, ds_s, vp_s, lp_s = _unit_stats(calib, X_synth[:, 2 * i],
                                             X_synth[:, 2 * i + 1])
        run_mean[u] = _relerr(mu_s, (ref.get("run_mu") or {}).get(u, 0.0), 1e-9)
        diff_std[u] = _relerr(ds_s, (ref.get("run_diff_std") or {}).get(u, 0.0), 1e-9)
        vane_p50[u] = _relerr(vp_s, (ref.get("vane_p50") or {}).get(u, 0.0), 1.0)
        low_p50[u] = _relerr(lp_s, (ref.get("low_p50") or {}).get(u, 0.0), 1.0)
        qs = run_len_quantiles(states[u])
        run_len[u] = qs.get("p50")

    def _max(d: dict[str, float]) -> float:
        return max(d.values(), default=0.0)

    # 维度① MMD（kernel 聚合特征）：合成 (cf, cg) vs 参考子样本，RBF + median heuristic
    mmd: dict[str, float] = {}
    for i, u in enumerate(units):
        sample = (ref.get("mmd_samples") or {}).get(u)
        if not sample:
            continue
        S = np.column_stack([X_synth[:, 2 * i], X_synth[:, 2 * i + 1]])
        mmd[u] = mmd_rbf(S, np.asarray(sample, dtype=np.float64))

    metrics = {
        "mode_tv": float(mode_tv),
        "run_mean_relerr_max": _max(run_mean),
        "diff_std_relerr_max": _max(diff_std),
        "vane_p50_relerr_max": _max(vane_p50),
        "low_p50_relerr_max": _max(low_p50),
        "mmd_max": _max(mmd),
    }

    # 维度① 补齐：KL（模式分布 + 运行域直方图）+ 自对比基线 + 阈值映射 0–1 分
    mode_kl = kl_divergence(mode_distribution(states),
                            ref.get("patterns", {}))
    run_hist_kl: dict[str, float] = {}
    for i, u in enumerate(units):
        hist = (ref.get("run_cf_hist") or {}).get(u)
        if not hist or not hist.get("edges"):
            continue
        cf = np.asarray(X_synth[:, 2 * i], dtype=np.float64)
        dens = hist_density(cf[cf > calib.run_threshold], hist["edges"])
        run_hist_kl[u] = kl_density(dens, hist.get("density") or [])

    env_cov: dict[str, dict[str, float]] = {}
    for i, u in enumerate(units):
        e = (ref.get("envelope") or {}).get(u) or {}
        if not e:
            continue
        env_cov[u] = {
            "cf": in_envelope(X_synth[:, 2 * i], e.get("cf", {})),
            "cg": in_envelope(X_synth[:, 2 * i + 1], e.get("cg", {})),
        }

    baseline = dict(ref.get("baseline") or {})
    ratio = {k: float(metrics[k]) / float(base)
             for k, base in baseline.items()
             if k in metrics and float(base) > 1e-12}
    thresholds = dict(_METRIC_THRESHOLDS)
    b_mmd = float(baseline.get("mmd_max", 0.0))
    if b_mmd > 1e-12:
        thresholds["mmd_max"] = max(0.01, 10.0 * b_mmd)
    items = {k: float(max(0.0, 1.0 - metrics[k] / thr))
             for k, thr in thresholds.items()
             if k in metrics and thr > 0}

    return {
        "mode_tv": float(mode_tv),
        "mode_kl": float(mode_kl),
        "mmd": mmd,
        "mmd_max": metrics["mmd_max"],
        "run_mean_relerr": run_mean,
        "run_mean_relerr_max": metrics["run_mean_relerr_max"],
        "diff_std_relerr": diff_std,
        "diff_std_relerr_max": metrics["diff_std_relerr_max"],
        "vane_p50_relerr": vane_p50,
        "vane_p50_relerr_max": metrics["vane_p50_relerr_max"],
        "low_p50_relerr": low_p50,
        "low_p50_relerr_max": metrics["low_p50_relerr_max"],
        "run_len_p50": run_len,
        "run_hist_kl": run_hist_kl,
        "run_hist_kl_max": _max(run_hist_kl),
        "envelope_coverage": env_cov,
        "baseline": baseline,
        "self_ratio": ratio,
        "score": {
            "thresholds": thresholds,
            "items": items,
            "aggregate": float(sum(items.values()) / len(items)) if items else None,
        },
    }


# ---------------------------------------------------------------- 维度③ 训练可用性原料

_LABEL_FAULT_CN = {"wear": "磨损", "surge": "喘振"}
_LABEL_SENSOR_CN = {"drift": "传感器漂移", "freeze": "传感器冻结",
                    "step": "传感器阶跃", "spike": "传感器尖峰"}
_LABEL_SIGNAL_CN = {"current": "电流通道", "guide_vane": "导叶通道"}


def labels_of(task: TaskConfig) -> dict:
    """类别标注（维度③ 原料①）：按生成条件（fault 配置）派生标签。

    真实侧 C3 类别若无独立标注，可按生成条件同口径反推（source=generated_condition，
    method 注明反推口径），评估侧据此直接消费类别标签与工况条件。
    """
    f = task.fault
    sig = str(getattr(f, "signal", "") or "")
    sig_cn = _LABEL_SIGNAL_CN.get(sig, sig or "全通道")
    label: list[str] = []
    if f.type == "sensor":
        sub = str(getattr(f, "sensor_subtype", "") or "")
        fault_cn = _LABEL_SENSOR_CN.get(sub, f"传感器{sub}")
    else:
        fault_cn = _LABEL_FAULT_CN.get(str(f.type), str(f.type))
    if f.type and f.type != "none":
        label = [f"氧化风机-{f.target_unit}#{sig_cn}-{fault_cn}"]
    return {
        "schema_ver": 1,
        "source": "generated_condition",
        "method": "生成条件标签（fault 配置派生；真实侧类别按同口径反推："
                  "故障类别×目标机组×信号通道）",
        "label": label,
        "is_anomaly": bool(label),
        "fault_type": f.type,
        "fault_subtype": (getattr(f, "sensor_subtype", None)
                          if f.type == "sensor" else None),
        "severity": f.severity,
        "target_unit": f.target_unit,
        "signal": sig or None,
        "operating_condition": {
            "scale_mode": task.calibration.scale_mode,
            "duration_days": task.operating.duration_days,
            "sample_interval_s": task.operating.sample_interval_s,
        },
    }


def value_envelope(calib: CalibParams, X_synth: np.ndarray) -> dict:
    """值域分位包络对照（维度③ 层 2）：真实 envelope vs 合成 min/P5/P50/P95/max。"""
    ref = calib.reference_stats or {}
    out: dict[str, dict] = {}
    for i, u in enumerate(calib.units):
        for j, ch in enumerate(("current", "guide_vane")):
            col = np.asarray(X_synth[:, 2 * i + j], dtype=np.float64)
            real = ((ref.get("envelope") or {}).get(u) or {}).get(
                "cf" if ch == "current" else "cg") or {}
            out[f"{u}.{ch}"] = {
                "real": real,
                "synth": envelope(col),
                "coverage_in_real_p5_p95": (in_envelope(col, real)
                                             if real else None),
            }
    return out


def _day_windows(n: int, sample_interval_s: float) -> list[tuple[int, int]]:
    per = max(int(round(86400.0 / float(sample_interval_s))), 1)
    return [(s, min(s + per, n)) for s in range(0, int(n), per)]


def _stats_of(x: np.ndarray) -> dict:
    q = np.percentile(x, [0.0, 5.0, 50.0, 95.0, 100.0])
    return {"mean": float(np.mean(x)), "std": float(np.std(x)),
            "min": float(q[0]), "p05": float(q[1]), "p50": float(q[2]),
            "p95": float(q[3]), "max": float(q[4]), "n": int(x.size)}


def sample_features(calib: CalibParams, X_synth: np.ndarray,
                    task: TaskConfig) -> dict:
    """样本级特征导出（维度③ 原料③）：按日×机组×通道统计 + feature_spec 约定。"""
    n = int(X_synth.shape[0])
    intv = float(task.operating.sample_interval_s)
    rows: list[dict] = []
    for d, (a, b) in enumerate(_day_windows(n, intv)):
        seg = X_synth[a:b]
        for i, u in enumerate(calib.units):
            cf = seg[:, 2 * i]
            cg = seg[:, 2 * i + 1]
            run_share = float(np.mean(cf > calib.run_threshold))
            rows.append({"day": d, "start_frame": a, "end_frame": b,
                         "unit": str(u), "channel": "current",
                         "features": _stats_of(cf), "run_share": run_share})
            rows.append({"day": d, "start_frame": a, "end_frame": b,
                         "unit": str(u), "channel": "guide_vane",
                         "features": _stats_of(cg), "run_share": run_share})
    return {
        "schema_ver": 1,
        "task_id": task.task_id,
        "feature_spec": {
            "granularity": "day",
            "row_key": ["day", "unit", "channel"],
            "features": ["mean", "std", "min", "p05", "p50", "p95",
                         "max", "n"],
            "units": {"current": "A", "guide_vane": "%"},
            "definition": "按 sample_interval_s 折算的自然日帧窗 × 机组 × 通道统计量；"
                          "run_share = 电流 > run_threshold 的帧占比",
        },
        "features": rows,
    }


def slices_of(task: TaskConfig, calib: CalibParams, states, n: int) -> dict:
    """切片清单（维度③ 原料⑤）：按天切片（含各台状态帧数）+ 每台状态段摘要。"""
    intv = float(task.operating.sample_interval_s)
    units = list(calib.units)
    slices: list[dict] = []
    for d, (a, b) in enumerate(_day_windows(n, intv)):
        per: dict[str, dict] = {}
        if states is not None:
            for u in units:
                st = np.asarray(states[u][a:b])
                per[str(u)] = {"RUN": int(np.sum(st == RUN)),
                               "STANDBY": int(np.sum(st == STANDBY)),
                               "OFF": int(np.sum(st == OFF))}
        slices.append({"id": f"day:{d:03d}", "kind": "day",
                       "start_frame": a, "end_frame": b,
                       "n_frames": b - a,
                       "per_unit_state_frames": per})
    seg_summary: dict[str, dict] = {}
    if states is not None:
        for u in units:
            segs = segments(np.asarray(states[u]))
            run_lens = [L for s, _, L in segs if s == RUN]
            seg_summary[str(u)] = {
                "n_run_segments": len(run_lens),
                "longest_run_min": (max(run_lens, default=0) * intv / 60.0),
                "median_run_min": (float(np.median(run_lens)) * intv / 60.0
                                   if run_lens else 0.0),
                "n_standby_segments": sum(1 for s, _, _ in segs
                                          if s == STANDBY),
                "n_off_segments": sum(1 for s, _, _ in segs if s == OFF),
            }
    return {"schema_ver": 1, "task_id": task.task_id, "slices": slices,
            "segment_summary": seg_summary}


def _update_categories_manifest(out_root: Path, task: TaskConfig,
                                labels: dict, status: str) -> Path:
    """任务级类别/工况清单台账（维度③ 原料②）：<out_root>/categories_manifest.json。"""
    p = out_root / "categories_manifest.json"
    data: dict = {"schema_ver": 1, "tasks": []}
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            data = {"schema_ver": 1, "tasks": []}
    tasks = [t for t in (data.get("tasks") or [])
             if t.get("task_id") != task.task_id]
    tasks.append({
        "task_id": task.task_id, "evt_id": evt_id_of(task),
        "label": list(labels["label"]), "is_anomaly": labels["is_anomaly"],
        "fault_type": labels["fault_type"],
        "fault_subtype": labels["fault_subtype"],
        "severity": labels["severity"],
        "target_unit": labels["target_unit"],
        "signal": labels["signal"],
        "operating_condition": labels["operating_condition"],
        "status": status,
    })
    tasks.sort(key=lambda t: str(t.get("task_id")))

    def _count(fn) -> dict:
        c: dict[str, int] = {}
        for t in tasks:
            k = str(fn(t))
            c[k] = c.get(k, 0) + 1
        return c

    data = {
        "schema_ver": 1,
        "categories": {
            "fault_types": _count(lambda t: t.get("fault_type")),
            "severities": _count(lambda t: t.get("severity")),
            "signals": _count(lambda t: t.get("signal")),
            "scale_modes": _count(
                lambda t: (t.get("operating_condition") or {}).get("scale_mode")),
            "is_anomaly": _count(lambda t: t.get("is_anomaly")),
        },
        "tasks": tasks,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    return p


def write_usability_artifacts(task: TaskConfig, out_root: Path, task_dir: Path,
                              calib: CalibParams, X2, states, labels: dict,
                              env_map: dict | None, status: str) -> list[Path]:
    """写维度③ 原料四件（labels / envelope / sample_features / slices）+ 台账。"""
    audit = task_dir / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    tid = task.task_id
    paths: list[Path] = []

    def _dump(suffix: str, obj: dict) -> None:
        p = audit / f"{tid}.{suffix}.json"
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        paths.append(p)

    _dump("labels", labels)
    if env_map is not None:
        _dump("envelope", {"schema_ver": 1, "task_id": tid,
                           "channels": env_map})
    if X2 is not None:
        n = int(X2.shape[0])
        _dump("sample_features", sample_features(calib, X2, task))
        _dump("slices", slices_of(task, calib, states, n))
    paths.append(_update_categories_manifest(out_root, task, labels, status))
    return paths


def build_run_json(task: TaskConfig, verdict: str, alignment: dict,
                   expected_findings: list[str], status: str,
                   reject_reason: str | None, generated_refs: list[str],
                   evals_ref, physical: dict | None = None,
                   labels: dict | None = None,
                   value_envelope: dict | None = None) -> dict:
    """Switch10 运行档案：六项字段 + expected_findings + evals 留痕（设计 §7.3）。

    algorithm 为 `{name, version}` 对象（version 取生成器代码常量），
    另含 caliber_ver / quality_schema_ver 与 quality.training_usability 占位。

    quality.m6_pass_rate 语义（m14-eval §4.2）：业务物理规则的严重度加权通过率
    ∈ [0,1]（`physical.score`），不是 noisecheck 后验结论；noisecheck 双通过模式
    另存 quality.noisecheck_verdict，逐条明细存 quality.physical_rules。
    """
    return {
        "task_id": task.task_id,
        "config_ver": task.config_ver,
        "caliber_ver": CALIBER_VER,
        "quality_schema_ver": QUALITY_SCHEMA_VER,
        "algorithm": {"name": task.algorithm, "version": ALGORITHM_VERSION},
        "input_samples": {
            "seed_set": [task.synthesis.seed],
            "sample_ref": task.calibration.source,
            "conditions": {
                "scale_mode": task.calibration.scale_mode,
                "duration_days": task.operating.duration_days,
                "sample_interval_s": task.operating.sample_interval_s,
                "start_time": task.operating.start_time,
            },
        },
        "params": {
            "asset": task.asset.model_dump(),
            "fault": task.fault.model_dump(),
            "operating": task.operating.model_dump(),
            "synthesis": task.synthesis.model_dump(),
        },
        "expected_findings": list(expected_findings),
        "quality": {
            "m6_pass_rate": float(physical["score"]) if physical else 0.0,
            "physical_rules": physical,
            "noisecheck_verdict": verdict,
            "dist_alignment": alignment,
            "ai_detect_rate": None,
            "training_usability": None,
            "manual_check": None,
            "downstream_gain": None,
        },
        "evals": evals_ref,
        "labels": labels,
        "value_envelope": value_envelope,
        "status": status,
        "reject_reason": reject_reason,
        "generated_refs": generated_refs,
        "occurred_at": datetime.now(timezone.utc).isoformat(),
    }


def build_descriptor(task: TaskConfig, labels: dict | None = None) -> dict:
    """EVT 描述文件：generated_data_indicator=1 + task_id + config_ver + algorithm
    + 生成条件标注（annotation_method / annotator / label，维度③ 原料①）。"""
    lb = labels or labels_of(task)
    return {
        "event_id": evt_id_of(task),
        "generated_data_indicator": 1,
        "task_id": task.task_id,
        "config_ver": task.config_ver,
        "algorithm": {"name": task.algorithm, "version": ALGORITHM_VERSION},
        "modality": task.modality,
        "annotation_method": "生成条件标签（fault 配置派生）",
        "annotator": "scada_sim（工艺数据合成器）",
        "label": list(lb["label"]),
    }


def archive(task: TaskConfig, csv_path: str | Path, calib: CalibParams,
            verdict: str, alignment: dict, expected_findings: list[str],
            status: str, reject_reason: str | None,
            report_path: str | Path, evals: dict[str, str] | None,
            physical: dict | None = None, X2=None, states=None) -> dict[str, str]:
    """⑤ 归档：CSV → Parquet（FDL convert 同源 schema）→ EVT 描述文件
    → audit（run.json / calib.json / 维度③原料×4）→ 缺件检查（任一缺件抛 RuntimeError）。

    evals = {名: 路径} 或 None（线 C 渲染失败降级，run.json 留痕 "unavailable"）。
    X2/states 为合成矩阵与状态序列（维度③ 特征导出/切片用；缺省则跳过对应产物）。
    """
    from app.fdl.converter import convert
    from app.fdl.field_reader import parse_file
    from app.fdl.validator import load_and_validate

    out_root = out_root_of(task)
    task_dir = out_root / task.task_id
    evt_dir = task_dir / evt_id_of(task)
    evt_dir.mkdir(parents=True, exist_ok=True)

    # 1) Parquet 落盘：validation CSV 经 FDL 读方向解析 → converter（<format>.*）
    fdl = load_and_validate(str(_ROOT / task.calibration.fdl))
    parsed = parse_file(str(csv_path), fdl)
    convert(parsed, fdl, evt_dir, file_name="unused")
    fmt = str(fdl["format"])
    parquet_path = evt_dir / f"{fmt}.parquet"
    schema_path = evt_dir / f"{fmt}.schema.json"

    # 2) EVT 挂接：descriptors/<EVT_ID>.json（indicator=1 + 生成条件标签）
    labels = labels_of(task)
    desc_path = evt_dir / "descriptors" / f"{evt_id_of(task)}.json"
    desc_path.parent.mkdir(parents=True, exist_ok=True)
    desc_path.write_text(
        json.dumps(build_descriptor(task, labels=labels),
                   ensure_ascii=False, indent=2), encoding="utf-8")

    # 3) 标定溯源快照：audit/<task_id>.calib.json
    calib_path = task_dir / "audit" / f"{task.task_id}.calib.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    calib_path.write_text(
        json.dumps(calib_to_json(calib), ensure_ascii=False, indent=2),
        encoding="utf-8")

    # 3b) 维度③ 训练可用性原料：labels / envelope / sample_features / slices + 台账
    env_map = (value_envelope(calib, X2) if X2 is not None else None)
    usability_paths = write_usability_artifacts(
        task, out_root, task_dir, calib, X2, states, labels, env_map, status)

    # 4) Switch10 运行档案：audit/<task_id>.run.json（证据外链 refs）
    refs = [_ref(parquet_path, out_root), _ref(schema_path, out_root),
            _ref(desc_path, out_root), _ref(calib_path, out_root),
            _ref(csv_path, out_root)]
    if Path(report_path).exists():
        refs.append(_ref(report_path, out_root))
    evals_ref = "unavailable"
    if evals:
        evals_ref = [_ref(p, out_root) for p in evals.values()]
        refs.extend(evals_ref)
    refs.extend(_ref(p, out_root) for p in usability_paths)
    run_json = build_run_json(task, verdict, alignment, expected_findings,
                              status, reject_reason, refs, evals_ref,
                              physical=physical, labels=labels,
                              value_envelope=env_map)
    run_path = task_dir / "audit" / f"{task.task_id}.run.json"
    run_path.write_text(
        json.dumps(run_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # 缺件检查（EVT 三件 + audit 两件；缺件即停）
    for p in (parquet_path, schema_path, desc_path, run_path, calib_path):
        if not p.exists():
            raise RuntimeError(f"归档缺件: {p.relative_to(out_root)}")
    return {"parquet": str(parquet_path), "schema": str(schema_path),
            "descriptor": str(desc_path), "run_json": str(run_path),
            "calib_json": str(calib_path)}
