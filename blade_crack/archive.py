"""归档：WAV → Parquet（复用 FDL converter）+ EVT 挂接 + run.json。

run.json 在 synthm 六项字段基础上，input_samples.conditions 增加
collection=near_field（合成侧近场采集声明，规格决策 5）。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.signal
import scipy.stats

from .task import TaskConfig
from .writeback import WAV_FDL

_ROOT = Path(__file__).resolve().parents[1]


def evt_id_of(task: TaskConfig) -> str:
    """task_id SYN-AUD-20260916-001 → EVT_SYN_20260916_001。"""
    parts = task.task_id.split("-")  # [SYN, AUD, 20260916, 001]
    return f"EVT_{parts[0]}_{parts[2]}_{parts[3]}"


def _ref(p: str | Path, out_root: Path) -> str:
    """证据引用：out_root 内 → 相对路径（/ 分隔）；外 → 绝对路径。"""
    p = Path(p)
    try:
        return str(p.relative_to(out_root)).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


def dist_alignment(real: np.ndarray, synth: np.ndarray,
                   fs: float) -> dict[str, float]:
    """对齐层指标：PSD Wasserstein + Hilbert 包络直方图 KL（synthm 同构）。"""
    _, pr = scipy.signal.welch(real, fs, nperseg=2048)
    _, ps = scipy.signal.welch(synth, fs, nperseg=2048)
    psd_wass = float(scipy.stats.wasserstein_distance(pr, ps))
    er = np.abs(scipy.signal.hilbert(real))
    es = np.abs(scipy.signal.hilbert(synth))
    lo = min(float(er.min()), float(es.min()))
    hi = max(float(er.max()), float(es.max()))
    hr, _ = np.histogram(er, bins=32, range=(lo, hi), density=True)
    hs, _ = np.histogram(es, bins=32, range=(lo, hi), density=True)
    eps = 1e-12
    hist_kl = float(np.sum(hr * np.log((hr + eps) / (hs + eps))))
    return {"psd_wass": psd_wass, "hist_kl": hist_kl}


def build_run_json(task: TaskConfig, verdict: str, alignment: dict,
                   status: str, reject_reason: str | None,
                   generated_refs: list[str]) -> dict:
    """Switch10 运行档案：六项字段 + status/reject_reason/generated_refs/
    occurred_at（synthm 同构）；conditions 加 collection=near_field。"""
    return {
        "task_id": task.task_id,
        "config_ver": task.config_ver,
        "algorithm": task.algorithm,
        "input_samples": {
            "seed_set": [task.synthesis.seed],
            "sample_ref": task.calibration.source,
            "conditions": {
                "collection": "near_field",
                "rotor_rpm": task.turbine.rotor_rpm,
                "sample_rate_hz": task.operating.sample_rate_hz,
                "duration_s": task.operating.duration_s,
            },
        },
        "params": {
            "turbine": task.turbine.model_dump(),
            "fault": task.fault.model_dump(),
            "operating": task.operating.model_dump(),
            "synthesis": task.synthesis.model_dump(),
        },
        "quality": {
            "m6_pass_rate": 1.0 if verdict == "pass" else 0.0,
            "dist_alignment": alignment,
            "ai_detect_rate": None,
            "manual_check": None,
            "downstream_gain": None,
        },
        "status": status,
        "reject_reason": reject_reason,
        "generated_refs": generated_refs,
        "occurred_at": datetime.now(timezone.utc).isoformat(),
    }


def build_descriptor(task: TaskConfig) -> dict:
    """EVT 描述文件：indicator=1 + task_id + config_ver + algorithm。"""
    return {
        "event_id": evt_id_of(task),
        "generated_data_indicator": 1,
        "task_id": task.task_id,
        "config_ver": task.config_ver,
        "algorithm": task.algorithm,
        "modality": task.modality,
        "annotation_method": None,
        "annotator": None,
        "label": [],
    }


def archive(task: TaskConfig, wav_path: str | Path, verdict: str,
            alignment: dict, status: str, reject_reason: str | None,
            report_path: str | Path) -> dict[str, str]:
    """⑤ 归档：WAV → Parquet（FDL convert 同源 schema）→ EVT 描述文件
    → audit/<task_id>.run.json。三件套任一缺件抛 RuntimeError（失败即停）。"""
    from app.fdl.converter import convert
    from app.fdl.field_reader import parse_file
    from app.fdl.validator import load_and_validate

    out_root = Path(task.output.root)
    if not out_root.is_absolute():
        out_root = _ROOT / out_root
    task_dir = out_root / task.task_id
    evt_dir = task_dir / evt_id_of(task)
    evt_dir.mkdir(parents=True, exist_ok=True)

    # 1) Parquet 落盘：写回 .wav 经 FDL 读方向解析（samples 数组列）→ converter
    fdl = load_and_validate(str(_ROOT / WAV_FDL))
    parsed = parse_file(str(wav_path), fdl)
    convert(parsed, fdl, evt_dir, file_name="unused")
    parquet_path = evt_dir / "wind_turbine_acoustic_wav.parquet"
    schema_path = evt_dir / "wind_turbine_acoustic_wav.schema.json"

    # 2) EVT 挂接：descriptors/<EVT_ID>.json（indicator=1）
    desc_path = evt_dir / "descriptors" / f"{evt_id_of(task)}.json"
    desc_path.parent.mkdir(parents=True, exist_ok=True)
    desc_path.write_text(
        json.dumps(build_descriptor(task), ensure_ascii=False, indent=2),
        encoding="utf-8")

    # 3) Switch10 运行档案：audit/<task_id>.run.json（证据外链 refs）
    refs = [_ref(parquet_path, out_root), _ref(desc_path, out_root),
            _ref(wav_path, out_root)]
    if Path(report_path).exists():
        refs.append(_ref(report_path, out_root))
    run_json = build_run_json(task, verdict, alignment, status,
                              reject_reason, refs)
    run_path = task_dir / "audit" / f"{task.task_id}.run.json"
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.write_text(
        json.dumps(run_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # 三件套结构检查（缺件即停）
    for p in (parquet_path, schema_path, desc_path, run_path):
        if not p.exists():
            raise RuntimeError(f"归档缺件: {p.relative_to(out_root)}")
    return {"parquet": str(parquet_path), "schema": str(schema_path),
            "descriptor": str(desc_path), "run_json": str(run_path)}
