"""gen_bt_sim.archive — ⑤ 归档三件套（EVT）+ audit 留痕 + SCADA 对齐评分。

产物矩阵（与 scada_sim 同构）：
- EVT 三件：`<format>.parquet` / `<format>.schema.json`（FDL convert 同源 schema）/
  `descriptors/<EVT_ID>.json`（generated_data_indicator=1 + 生成条件标注）；
- audit：`<task_id>.run.json`（Switch10 六项 + expected_findings + evals 留痕 + labels /
  value_envelope）/ `<task_id>.calib.json`（GenBtCalib 快照）/ `validation/noisecheck_report.json`
  / 维度③原料×4（labels / envelope / sample_features / slices）
  + `<out_root>/categories_manifest.json`（任务级类别/工况台账）。

dist_alignment（④ 标志评分）按 GEN-BT 单机组口径：
模式 TV（H/L/- 占比）+ 运行功率均值相对误差 + 运行域轴承温度中位相对误差
+ 运行段长中位相对误差 + 运行域 BT 低通 diff_std 相对误差。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scada_sim.calibrate import _diff_std_lowpass, _segments, _states_of
from scada_sim.features import (envelope, in_envelope, kl_divergence,
                                mmd_rbf, mode_distribution, tv_distance)
from . import ALGORITHM_VERSION, CALIBER_VER, QUALITY_SCHEMA_VER
from .calibrate import GenBtCalib, calib_to_json
from .state_machine import OFF, RUN, STANDBY, segments
from .template import get_template

_ROOT = Path(__file__).resolve().parents[1]        # synthmdata 根
_FDL_ROOT = _ROOT.parent / "FDL-engine"            # FDL 解析器仓库根（与 synthmdata 平级）

# 阈值映射 0–1 分：mode_tv 用文档阈值；其余用自对比基线×10（m14-eval §4.1）
_GT_TV_MAX = 0.15
_SELF_RATIO_MAX = 10.0

def _score_01(metrics: dict, baseline: dict) -> dict:
    thr = {"mode_tv": _GT_TV_MAX}
    for k in ("run_mean_relerr", "bt_run_p50_relerr",
              "run_len_p50_relerr", "bt_diff_std_relerr", "mmd"):
        b = float((baseline or {}).get(k, 0.0))
        if b > 1e-12:
            thr[k] = _SELF_RATIO_MAX * b
    items = {k: float(max(0.0, 1.0 - metrics[k] / t))
             for k, t in thr.items() if k in metrics and t > 0}
    return {"thresholds": thr, "items": items,
            "aggregate": float(sum(items.values()) / len(items)) if items else None}


def _fdl_modules():
    """导入 FDL 解析器三件（convert / parse_file / load_and_validate）。

    `app` 是 FDL-engine 与 noisecheck 共用的顶层包名：后验子进程需要在
    PYTHONPATH 里指向 noisecheck，于是 `import app` 会命中 noisecheck/app
    （无 fdl 子包）而报 ModuleNotFoundError: No module named 'app.fdl'。
    这里把 FDL-engine 提到 sys.path 最前，并清掉已解析到其它仓库的 app*。
    """
    import sys
    root = str(_FDL_ROOT)
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    for name in [m for m in list(sys.modules) if m == "app" or m.startswith("app.")]:
        f = getattr(sys.modules[name], "__file__", None)
        if not f or not str(Path(f).resolve()).startswith(root):
            del sys.modules[name]
    from app.fdl.converter import convert
    from app.fdl.field_reader import parse_file
    from app.fdl.validator import load_and_validate
    return convert, parse_file, load_and_validate


def out_root_of(task) -> Path:
    """任务输出根目录（相对路径按 synthmdata 仓库根解析）。"""
    out_root = Path(task.output.root)
    return out_root if out_root.is_absolute() else _ROOT / out_root


def task_dir_of(task) -> Path:
    """任务归档目录 <out_root>/<task_id>。"""
    return out_root_of(task) / task.task_id


def evt_id_of(task) -> str:
    """task_id SYN-GENBT-20261125-001 → EVT_SYN_20261125_001。"""
    parts = task.task_id.split("-")
    return f"EVT_{parts[0]}_{parts[2]}_{parts[3]}"


def _ref(p: str | Path, out_root: Path) -> str:
    """证据引用：out_root 内 → 相对路径（/ 分隔）；外 → 绝对路径。"""
    p = Path(p)
    try:
        return str(p.relative_to(out_root)).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


def _relerr(s: float, r: float, floor: float) -> float:
    """|s−r| / max(|r|, floor)。"""
    return float(abs(float(s) - float(r)) / max(abs(float(r)), float(floor)))


def dist_alignment(cal: GenBtCalib, X: np.ndarray, template) -> dict:
    """单机组对齐指标（判据 2/3 证据；列下标取模板声明）。"""
    ref = cal.reference or {}
    cols = template.all_channel_indices()
    bp = np.asarray(X[:, cols["BP"]], dtype=np.float64)
    bt = np.asarray(X[:, cols["BT"]], dtype=np.float64)
    st = _states_of(bp)
    segs = _segments(st)
    run = st == 0
    shares = {"H": float(np.mean(st == 0)), "L": float(np.mean(st == 1)),
              "-": float(np.mean(st == 2))}
    mode_tv = tv_distance(shares, ref.get("state_shares", {}))
    run_mu = float(bp[run].mean()) if run.any() else 0.0
    bt_run = float(np.median(bt[run])) if run.any() else 0.0
    lens = [L for s, _, L in segs if s == 0]
    run_len_p50 = float(np.median(lens)) if lens else 0.0
    ds = _diff_std_lowpass(bt, segs) if run.any() else 0.0
    mmd_ns = ref.get("mmd_samples") or []
    mmd = (mmd_rbf(np.column_stack([bp, bt]), np.asarray(mmd_ns, dtype=np.float64))
           if mmd_ns else 0.0)
    metrics = {
        "mode_tv": float(mode_tv),
        "run_mean_relerr": _relerr(run_mu, float(ref.get("run_mu", 0.0)), 1.0),
        "bt_run_p50_relerr": _relerr(bt_run, float(ref.get("bt_run_p50", 0.0)), 1.0),
        "run_len_p50_relerr": _relerr(run_len_p50,
                                      float((ref.get("run_len_p") or [0, 0, 0])[1]),
                                      10.0),
        "bt_diff_std_relerr": _relerr(ds, float(ref.get("bt_diff_std", 0.0)), 1e-9),
        "mmd": float(mmd),
    }
    mode_kl = kl_divergence(shares, ref.get("state_shares", {}))
    env_ref = ref.get("envelope") or {}
    env_cov = {c: in_envelope(X[:, cols[c]], env_ref[c])
               for c in template.data_columns()
               if c in cols and c in env_ref}
    baseline = dict(ref.get("baseline") or {})
    ratio = {k: metrics[k] / float(base)
             for k, base in baseline.items()
             if k in metrics and float(base) > 1e-12}
    return {
        **metrics,
        "mode_kl": float(mode_kl),
        "run_mu_rel": run_mu,
        "bt_run_p50": bt_run,
        "run_len_p50": run_len_p50,
        "bt_diff_std": float(ds),
        "state_shares": shares,
        "envelope_coverage": env_cov,
        "baseline": baseline,
        "self_ratio": ratio,
        "score": _score_01(metrics, baseline),
    }


# ---------------------------------------------------------------- 维度③ 训练可用性原料

_LABEL_FAULT_CN = {"bearing_drift": "轴承温升漂移"}
_LABEL_SENSOR_CN = {"drift": "传感器漂移", "freeze": "传感器冻结",
                    "step": "传感器阶跃", "spike": "传感器尖峰"}
_LABEL_SIGNAL_CN = {"power": "功率通道", "bearing_temp": "轴承温度通道"}


def labels_of(task) -> dict:
    """类别标注（维度③ 原料①）：按生成条件（fault 配置）派生标签并留痕口径。"""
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
        label = [f"风电发电机-{f.target_unit}#{sig_cn}-{fault_cn}"]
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


def value_envelope(cal: GenBtCalib, X: np.ndarray, template) -> dict:
    """值域分位包络对照（维度③ 层 2）：真实 envelope vs 合成 min/P5/P50/P95/max。"""
    ref = cal.reference or {}
    cols = template.all_channel_indices()
    out: dict[str, dict] = {}
    for c, i in cols.items():
        col = np.asarray(X[:, i], dtype=np.float64)
        real = (ref.get("envelope") or {}).get(c) or {}
        out[c] = {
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


def sample_features(X: np.ndarray, states, task, template) -> dict:
    """样本级特征导出（维度③ 原料③）：按日×通道统计 + feature_spec 约定。"""
    n = int(X.shape[0])
    intv = float(task.operating.sample_interval_s)
    cols = template.all_channel_indices()
    units = {"A1": "m/s", "BP": "kW", "BS": "℃", "BT": "℃", "BU": "℃"}
    rows: list[dict] = []
    st = np.asarray(states) if states is not None else None
    for d, (a, b) in enumerate(_day_windows(n, intv)):
        seg = X[a:b]
        run_share = (float(np.mean(st[a:b] == RUN)) if st is not None
                     else None)
        for c, i in cols.items():
            rows.append({"day": d, "start_frame": a, "end_frame": b,
                         "channel": c,
                         "features": _stats_of(seg[:, i]),
                         "run_share": run_share})
    return {
        "schema_ver": 1,
        "task_id": task.task_id,
        "feature_spec": {
            "granularity": "day",
            "row_key": ["day", "channel"],
            "features": ["mean", "std", "min", "p05", "p50", "p95",
                         "max", "n"],
            "units": {c: units.get(c, "") for c in cols},
            "definition": "按 sample_interval_s 折算的自然日帧窗 × 通道统计量；"
                          "run_share = 状态机 RUN 帧占比",
        },
        "features": rows,
    }


def slices_of(task, states, n: int) -> dict:
    """切片清单（维度③ 原料⑤）：按天切片（含状态帧数）+ 状态段摘要。"""
    intv = float(task.operating.sample_interval_s)
    st = np.asarray(states) if states is not None else None
    slices: list[dict] = []
    for d, (a, b) in enumerate(_day_windows(n, intv)):
        item: dict = {"id": f"day:{d:03d}", "kind": "day",
                      "start_frame": a, "end_frame": b, "n_frames": b - a}
        if st is not None:
            w = st[a:b]
            item["state_frames"] = {"RUN": int(np.sum(w == RUN)),
                                    "STANDBY": int(np.sum(w == STANDBY)),
                                    "OFF": int(np.sum(w == OFF))}
        slices.append(item)
    seg_summary: dict = {}
    if st is not None:
        segs = segments(st)
        run_lens = [L for s, _, L in segs if s == RUN]
        seg_summary = {
            "n_run_segments": len(run_lens),
            "longest_run_min": max(run_lens, default=0) * intv / 60.0,
            "median_run_min": (float(np.median(run_lens)) * intv / 60.0
                               if run_lens else 0.0),
            "n_standby_segments": sum(1 for s, _, _ in segs if s == STANDBY),
            "n_off_segments": sum(1 for s, _, _ in segs if s == OFF),
        }
    return {"schema_ver": 1, "task_id": task.task_id, "slices": slices,
            "segment_summary": seg_summary}


def _update_categories_manifest(out_root: Path, task, labels: dict,
                                status: str) -> Path:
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


def write_usability_artifacts(task, out_root: Path, task_dir: Path, cal,
                              template, X2, states, labels: dict,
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
        _dump("sample_features", sample_features(X2, states, task, template))
        _dump("slices", slices_of(task, states, n))
    paths.append(_update_categories_manifest(out_root, task, labels, status))
    return paths


def build_run_json(task, verdict: str, alignment: dict,
                   expected_findings: list[str], status: str,
                   reject_reason: str | None, refs: list[str],
                   evals_ref, physical: dict | None = None,
                   labels: dict | None = None,
                   value_envelope: dict | None = None) -> dict:
    """Switch10 运行档案（字段与 scada_sim 同构，便于统一消费）。

    algorithm 为 `{name, version}` 对象（version 取生成器代码常量），
    另含 caliber_ver / quality_schema_ver 与 quality.training_usability 占位。

    quality.m6_pass_rate = 业务物理规则严重度加权通过率（physical.score）；
    noisecheck 双通过模式另存 quality.noisecheck_verdict。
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
        "generated_refs": list(refs),
        "occurred_at": datetime.now(timezone.utc).isoformat(),
    }


def build_descriptor(task, labels: dict | None = None) -> dict:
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
        "annotator": "gen_bt_sim（工艺数据合成器）",
        "label": list(lb["label"]),
    }


def archive(task, csv_path: str | Path, cal: GenBtCalib, verdict: str,
            alignment: dict, expected_findings: list[str], status: str,
            reject_reason: str | None, report_path: str | Path,
            evals: dict[str, str] | None = None,
            physical: dict | None = None, X2=None, states=None) -> dict[str, str]:
    """CSV → Parquet（FDL convert）→ EVT 描述文件 → audit（含维度③原料）→ 缺件检查。"""
    convert, parse_file, load_and_validate = _fdl_modules()
    template = get_template(task.asset.template)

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

    # 2) EVT 挂接（生成条件标签）
    labels = labels_of(task)
    desc_path = evt_dir / "descriptors" / f"{evt_id_of(task)}.json"
    desc_path.parent.mkdir(parents=True, exist_ok=True)
    desc_path.write_text(json.dumps(build_descriptor(task, labels=labels),
                                    ensure_ascii=False, indent=2),
                         encoding="utf-8")

    # 3) 标定溯源快照
    calib_path = task_dir / "audit" / f"{task.task_id}.calib.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    calib_path.write_text(json.dumps(calib_to_json(cal), ensure_ascii=False,
                                     indent=2), encoding="utf-8")

    # 3b) 维度③ 训练可用性原料
    env_map = (value_envelope(cal, X2, template) if X2 is not None else None)
    usability_paths = write_usability_artifacts(
        task, out_root, task_dir, cal, template, X2, states, labels, env_map,
        status)

    # 4) 运行档案（证据外链 refs）
    refs = [_ref(parquet_path, out_root), _ref(schema_path, out_root),
            _ref(desc_path, out_root), _ref(calib_path, out_root),
            _ref(csv_path, out_root)]
    if Path(report_path).exists():
        refs.append(_ref(report_path, out_root))
    evals_ref: object = "unavailable"
    if evals:
        evals_ref = [_ref(p, out_root) for p in evals.values()]
        refs.extend(evals_ref)
    refs.extend(_ref(p, out_root) for p in usability_paths)
    run_json = build_run_json(task, verdict, alignment, expected_findings,
                              status, reject_reason, refs, evals_ref,
                              physical=physical, labels=labels,
                              value_envelope=env_map)
    run_path = task_dir / "audit" / f"{task.task_id}.run.json"
    run_path.write_text(json.dumps(run_json, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    # 缺件检查（EVT 三件 + audit 两件；缺件即停）
    for p in (parquet_path, schema_path, desc_path, run_path, calib_path):
        if not p.exists():
            raise RuntimeError(f"归档缺件: {p.relative_to(out_root)}")
    return {"parquet": str(parquet_path), "schema": str(schema_path),
            "descriptor": str(desc_path), "run_json": str(run_path),
            "calib_json": str(calib_path)}
